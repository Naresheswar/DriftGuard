"""Delayed labels and scheduled checks, against real PostgreSQL."""

from dataclasses import replace
from datetime import timedelta

import numpy as np
import polars as pl
import pytest
from psycopg.types.json import Jsonb

from driftguard.features.batch import build_features
from driftguard.features.core import FEATURES
from driftguard.monitoring import checks
from driftguard.simulation.changes import fraud_moves_in_person, prices_rise
from driftguard.streaming import replay as replayer


@pytest.fixture
def quick(cfg):
    """The generated stream is small, so accept smaller samples."""
    limits = replace(cfg.monitoring, min_rows=20, min_frauds=2)
    return replace(cfg, monitoring=limits)


@pytest.fixture
def scored(client, db, prepared, loaded, cfg, tmp_path):
    """A stored stream with predictions, as the service would leave it."""
    transactions, labels = prepared
    built = build_features(transactions)
    probability = loaded.model.predict_proba(built.select(FEATURES).to_numpy())[:, 1]
    rows = replayer.stream_rows(transactions, cfg)
    scores = built.with_columns(score=probability).fill_nan(None)
    joined = rows.select("transaction_id").join(scores, on="transaction_id", maintain_order="left")
    names = ", ".join(rows.columns)
    with db.cursor() as cursor:
        cursor.executemany(
            f"INSERT INTO transactions ({names}) VALUES ({', '.join(['%s'] * rows.width)})",
            rows.rows(),
        )
        cursor.executemany(
            """INSERT INTO predictions 
               VALUES (%s, 'test-1', 'current', %s, 0.5, %s, '[]', %s, 1)""",
            [
                (
                    r.pop("transaction_id"),
                    score := r.pop("score"),
                    "flag" if score >= 0.5 else "allow",
                    Jsonb(r),
                )
                for r in joined.to_dicts()
            ],
        )
    valid = built.filter(
        pl.col("transaction_id").is_in(
            transactions.filter(
                pl.col("event_time").is_between(
                    cfg.split.valid_start, cfg.split.stream_start, closed="left"
                )
            )["transaction_id"].to_list()
        )
    )
    y = valid.join(labels, on="transaction_id", maintain_order="left")["is_fraud"].to_numpy()
    checks.make_reference(db, loaded, valid, y)
    path = tmp_path / "labels.parquet"
    labels.write_parquet(path)
    return path


def test_labels_wait_for_their_delay(scored, db, cfg):
    now = cfg.split.stream_start + timedelta(days=20)
    checks.advance_clock(db, now)
    released = checks.release_labels(db, scored, cfg)
    latest, waiting = db.execute(
        """SELECT max(l.event_time), count(*) FILTER (WHERE l.transaction_id IS NULL
               AND t.event_time <= %s)
           FROM transactions t LEFT JOIN labels l USING (transaction_id)""",
        (now - cfg.label_delay,),
    ).fetchone()
    assert released > 0
    assert latest <= now - cfg.label_delay
    assert waiting == 0
    assert db.execute("SELECT max(available_at) FROM labels").fetchone()[0] <= now
    assert checks.release_labels(db, scored, cfg) == 0  # nothing new, nothing repeated


def test_released_labels_are_correct(scored, db, cfg, prepared):
    checks.advance_clock(db, cfg.split.stream_start + timedelta(days=30))
    checks.release_labels(db, scored, cfg)
    truth = dict(prepared[1].select("transaction_id", "is_fraud").iter_rows())
    saved = db.execute("SELECT transaction_id, is_fraud FROM labels").fetchall()
    assert all(truth[i] == fraud for i, fraud in saved)


def test_labels_are_only_released_for_scored_transactions(scored, db, cfg):
    db.execute("DELETE FROM predictions WHERE transaction_id % 2 = 0")
    db.execute("DELETE FROM transactions WHERE transaction_id % 2 = 0")
    checks.advance_clock(db, cfg.split.stream_end)
    checks.release_labels(db, scored, cfg)
    assert db.execute("SELECT count(*) FROM labels WHERE transaction_id % 2 = 0").fetchone()[0] == 0


def test_clock_never_goes_back(client, db, cfg):
    later = cfg.split.stream_start + timedelta(days=5)
    checks.advance_clock(db, later)
    checks.advance_clock(db, cfg.split.stream_start)
    assert checks.read_clock(db) == later


def test_only_finished_periods_are_checked_and_only_once(scored, db, quick):
    # Day 34: four full weeks and a full 28-day period, but its last labels are due on day 35.
    checks.advance_clock(db, quick.split.stream_start + timedelta(days=34))
    checks.release_labels(db, scored, quick)
    assert len({r["window_start"] for r in checks.run_drift(db, quick)}) == 4
    assert checks.run_performance(db, quick) == []
    checks.advance_clock(db, quick.split.stream_start + timedelta(days=35))
    checks.release_labels(db, scored, quick)
    assert len(checks.run_performance(db, quick)) == 1
    checks.run_drift(db, quick)
    assert checks.run_drift(db, quick) == checks.run_performance(db, quick) == []


def test_missing_labels_stop_the_performance_check(scored, db, quick):
    checks.advance_clock(db, quick.split.stream_start + timedelta(days=35))
    with pytest.raises(ValueError, match="Labels are missing"):
        checks.run_performance(db, quick)


def test_a_model_without_a_reference_is_not_ignored(scored, db, quick):
    db.execute("DELETE FROM reference_profiles")
    checks.advance_clock(db, quick.split.stream_start + timedelta(days=8))
    with pytest.raises(ValueError, match="No reference"):
        checks.run_drift(db, quick)


def test_input_drift_raises_an_alert_and_leaves_the_model_alone(scored, client, db, quick):
    db.execute("UPDATE predictions SET features = jsonb_set(features, '{amount}', '9999')")
    checks.advance_clock(db, quick.split.stream_start + timedelta(days=8))
    amount = next(r for r in checks.run_drift(db, quick) if r["feature"] == "amount")
    assert amount["status"] == "alert"
    assert client.get("/health").json()["model_version"] == "test-1"


def test_prefect_flow_runs_all_steps(scored, db, quick, monkeypatch):
    from prefect.testing.utilities import prefect_test_harness

    from driftguard.monitoring import flow

    folder = replace(quick, processed_dir=scored.parent)
    monkeypatch.setattr(flow.manage, "reason_to_retrain", lambda *_: None)
    monkeypatch.setattr(flow, "load_config", lambda _: folder)
    checks.advance_clock(db, quick.split.stream_start + timedelta(days=35))
    with prefect_test_harness():
        result = flow.monitoring("unused")
    assert result["labels_released"] > 0
    assert (result["weeks_checked"], result["performance_periods_checked"]) == (5, 1)
    assert result["model"] == "no reason to retrain"


def test_metrics_count_decisions_and_repeats(client, prepared, cfg):
    rows = replayer.stream_rows(prepared[0], cfg).filter(pl.col("customer_id") == 3)
    row = rows.with_columns(pl.col("event_time").dt.to_string()).to_dicts()[0]
    client.post("/score", json=row)
    client.post("/score", json=row)
    client.post("/score", json={**row, "amount": 1.23})
    text = client.get("/metrics").text
    assert "driftguard_repeated_requests_total 1.0" in text
    assert 'driftguard_request_seconds_count{status="200"} 2.0' in text
    assert 'driftguard_request_seconds_count{status="409"} 1.0' in text
    assert 'driftguard_model_info{version="test-1"} 1.0' in text


def test_simulated_changes_do_what_they_say(prepared):
    transactions, labels = prepared
    fraud_ids = labels.filter("is_fraud")["transaction_id"]
    raised = prices_rise(transactions, fraud_ids)
    np.testing.assert_allclose(raised["amount"], transactions["amount"] * 1.5)
    moved = fraud_moves_in_person(transactions, fraud_ids)
    is_fraud = moved["transaction_id"].is_in(fraud_ids.to_list())
    assert (moved.filter(is_fraud)["channel"] != "Online Transaction").all()
    assert moved.filter(~is_fraud).equals(transactions.filter(~is_fraud))
