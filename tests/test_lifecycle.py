"""Silent testing, promotion and rollback, against real PostgreSQL, Redis and MLflow."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta

import numpy as np
import polars as pl
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from driftguard.features.batch import build_features
from driftguard.lifecycle import deployment, manage
from driftguard.models.registry import champion_version, register, set_alias
from driftguard.monitoring import checks
from driftguard.serving import store
from driftguard.serving.app import create_app
from driftguard.serving.scorer import LoadedModel
from driftguard.streaming import replay as replayer


class Broken:
    """A model that loads but cannot score."""

    threshold_ = 0.5

    def __init__(self, scorer):
        self.scorer = scorer

    def predict_proba(self, x):
        raise RuntimeError("broken model")


@pytest.fixture
def quick(cfg):
    limits = replace(cfg.lifecycle, min_frauds=5, min_calibration_frauds=5, holdout_customers=0.5)
    return replace(cfg, lifecycle=limits)


@pytest.fixture
def service(cfg, loaded, fresh):
    versions = {
        "test-1": loaded,
        "test-2": LoadedModel(loaded.model, "test-2"),
        "broken": LoadedModel(Broken(loaded.model.scorer), "broken"),
    }
    with TestClient(create_app(cfg, versions)) as client:
        yield client


@pytest.fixture
def rows(prepared, cfg):
    stream = replayer.stream_rows(prepared[0], cfg).filter(pl.col("customer_id") == 3)
    return stream.with_columns(pl.col("event_time").dt.to_string()).to_dicts()


def wait_for(client, **expected) -> dict:
    for _ in range(100):
        health = client.get("/health").json()
        if all(health[k] == v for k, v in expected.items()):
            return health
        time.sleep(0.05)
    raise AssertionError(f"Expected {expected}, still {health}")


def start_test(db, version, start) -> deployment.Deployment:
    now = deployment.current(db)
    return deployment.record(db, now, "testing", now.champion, now.previous, version, start)


def answers(db, role) -> list:
    return db.execute(
        "SELECT model_version, score FROM predictions WHERE role = %s", (role,)
    ).fetchall()


# --- Silent scoring and switching ---


def test_the_challenger_scores_silently(service, db, rows, cfg):
    start_test(db, "test-2", cfg.split.stream_start)
    wait_for(service, silent_version="test-2")
    answer = service.post("/score", json=rows[0]).json()
    assert answer["model_version"] == "test-1"
    assert answers(db, "current") == [("test-1", answer["score"])]
    assert answers(db, "silent") == [("test-2", answer["score"])]  # the same model twice
    service.post("/score", json=rows[0])
    assert len(answers(db, "silent")) == 1


def test_a_broken_challenger_never_affects_the_answer(service, db, rows, cfg):
    before = service.post("/score", json=rows[0]).json()
    start_test(db, "broken", cfg.split.stream_start)
    wait_for(service, silent_version="broken")
    response = service.post("/score", json=rows[1])
    assert response.status_code == 200
    assert response.json()["model_version"] == before["model_version"] == "test-1"
    assert answers(db, "silent") == []
    assert "driftguard_silent_failures_total 1.0" in service.get("/metrics").text


def test_the_model_changes_without_a_restart_and_without_errors(service, db, rows, cfg):
    def send(row):
        return service.post("/score", json=row)

    now = start_test(db, "test-2", cfg.split.stream_start)
    responses = [send(r) for r in rows[:5]]
    deployment.record(db, now, "promoted", "test-2", "test-1")
    deadline = time.time() + 5
    for row in rows[5:]:
        responses.append(send(row))
        if responses[-1].json()["model_version"] == "test-2" or time.time() > deadline:
            break
        time.sleep(0.05)
    assert {r.status_code for r in responses} == {200}
    assert responses[0].json()["model_version"] == "test-1"
    assert responses[-1].json()["model_version"] == "test-2"


def test_a_champion_that_cannot_load_leaves_the_old_one_working(service, db, rows):
    now = deployment.current(db)
    deployment.record(db, now, "promoted", "missing", "test-1")
    assert wait_for(service, status="model change failed")["model_version"] == "test-1"
    assert service.post("/score", json=rows[0]).json()["model_version"] == "test-1"
    deployment.rollback(db)
    wait_for(service, status="ok", model_version="test-1")


def test_the_service_starts_even_if_the_challenger_cannot_load(cfg, loaded, fresh, db, rows):
    deployment.ensure_started(db, "test-1")
    start_test(db, "missing", cfg.split.stream_start)
    with TestClient(create_app(cfg, {"test-1": loaded})) as client:
        assert client.get("/health").json()["status"] == "model change failed"
        assert client.post("/score", json=rows[0]).status_code == 200


# --- Rollback and history ---


def test_rollback_works_once_and_never_returns_to_the_bad_model(service, db):
    now = deployment.current(db)
    deployment.record(db, now, "promoted", "test-2", "test-1")
    wait_for(service, model_version="test-2")
    started = time.perf_counter()
    assert deployment.rollback(db).champion == "test-1"
    wait_for(service, model_version="test-1")
    assert time.perf_counter() - started < 5
    with pytest.raises(ValueError, match="no earlier model"):
        deployment.rollback(db)
    assert deployment.current(db).champion == "test-1"


def test_two_changes_at_once_cannot_both_win(service, cfg):
    def change(name):
        with psycopg.connect(cfg.serving.postgres_url, autocommit=True) as conn:
            try:
                return deployment.record(conn, seen, "promoted", name, "test-1").champion
            except ValueError:
                return None

    with psycopg.connect(cfg.serving.postgres_url, autocommit=True) as conn:
        seen = deployment.current(conn)
    with ThreadPoolExecutor(8) as pool:
        winners = [w for w in pool.map(change, ["test-2"] * 8) if w]
    assert winners == ["test-2"]


def test_processes_starting_together_agree_on_one_first_model(fresh, cfg):
    def start(_):
        with psycopg.connect(cfg.serving.postgres_url, autocommit=True) as conn:
            store.create_tables(conn)
            return deployment.ensure_started(conn, "test-1").id

    with ThreadPoolExecutor(8) as pool:
        assert len(set(pool.map(start, range(8)))) == 1


def test_rollback_can_tell_when_every_process_has_changed(service, db, cfg, loaded):
    versions = {"test-1": loaded, "test-2": LoadedModel(loaded.model, "test-2")}
    now = deployment.current(db)
    with TestClient(create_app(cfg, versions)):
        assert deployment.workers_ready(db, now.id) == (2, 2)
        later = deployment.record(db, now, "promoted", "test-2", "test-1")
        deadline = time.time() + 5
        while deployment.workers_ready(db, later.id) != (2, 2):
            assert time.time() < deadline
            time.sleep(0.05)
    assert deployment.workers_ready(db, later.id) == (1, 1)  # a stopped process is not waited for


def test_reset_removes_models_trained_during_the_stream(service, db, cfg, prepared, redis):
    deployment.record(db, deployment.current(db), "promoted", "test-2", "test-1")
    replayer.seed(cfg, prepared[0], redis, reset=True)
    now = deployment.current(db)
    assert (now.event, now.champion, now.previous) == ("initial", "test-1", None)


# --- The decision ---


@pytest.fixture
def stored(service, db, prepared, quick, tmp_path, monkeypatch, loaded):
    """The whole stream, scored by a champion that misses every fraud.

    Returns a function that adds the challenger's answers and sets the clock.
    """
    transactions, labels = prepared
    stream = replayer.stream_rows(transactions, quick)
    built = stream.select("transaction_id").join(
        build_features(transactions), on="transaction_id", maintain_order="left"
    )
    marks = ", ".join(["%s"] * stream.width)
    with db.cursor() as cursor:
        cursor.executemany(
            f"INSERT INTO transactions ({', '.join(stream.columns)}) VALUES ({marks})",
            stream.rows(),
        )
        cursor.executemany(
            """INSERT INTO predictions
               VALUES (%s, 'test-1', 'current', 0.01, 0.5, 'allow', '[]', %s, 1)""",
            [(r.pop("transaction_id"), Jsonb(r)) for r in built.fill_nan(None).to_dicts()],
        )
    path = tmp_path / "labels.parquet"
    labels.write_parquet(path)
    aliases = []
    monkeypatch.setattr(manage, "load_version", lambda _, v: LoadedModel(loaded.model, v))
    monkeypatch.setattr(manage, "set_alias", lambda _, name, v: aliases.append((name, v)))
    start_test(db, "test-2", quick.split.stream_start)

    def run(days: int, good: bool = True, share: int = 1) -> deployment.Deployment | None:
        ids = stream["transaction_id"].to_list()[::share]
        frauds = set(labels.filter("is_fraud")["transaction_id"])
        score = [0.95 if (i in frauds) == good else 0.0001 for i in ids]
        with db.cursor() as cursor:
            cursor.executemany(
                """INSERT INTO predictions
                   VALUES (%s, 'test-2', 'silent', %s, 0.5, %s, '[]', '{}', 1)""",
                [(i, s, "flag" if s >= 0.5 else "allow") for i, s in zip(ids, score, strict=True)],
            )
        checks.advance_clock(db, quick.split.stream_start + timedelta(days=days))
        checks.release_labels(db, path, quick)
        return manage.judge_challenger(db, quick)

    run.aliases = aliases
    return run


def details(db) -> dict:
    return db.execute("SELECT details FROM deployments ORDER BY id DESC LIMIT 1").fetchone()[0]


def test_a_better_challenger_is_promoted(stored, db, service):
    done = stored(days=60)
    assert (done.event, done.champion, done.previous) == ("promoted", "test-2", "test-1")
    assert all(r["passed"] for r in details(db)["rules"])
    assert stored.aliases == [("champion", "test-2")]
    # Drift checks can watch the new model from its first day.
    assert "test-2" in dict(db.execute("SELECT model_version, 1 FROM reference_profiles"))
    wait_for(service, model_version="test-2", silent_version=None)


def test_a_worse_challenger_is_rejected(stored, db, service):
    done = stored(days=60, good=False)
    assert (done.event, done.champion, done.challenger) == ("rejected", "test-1", None)
    assert stored.aliases == []
    wait_for(service, model_version="test-1", silent_version=None)


def test_a_challenger_that_skipped_transactions_is_rejected(stored, db):
    assert stored(days=60, share=2).event == "rejected"
    assert "scored" in details(db)["reason"]


def test_no_decision_before_the_minimum_days_have_labels(stored, db, quick):
    # On day 20 only 13 days have labels.
    assert stored(days=20) is None
    assert deployment.current(db).challenger == "test-2"


def test_a_test_without_enough_frauds_ends_in_rejection(stored, db, quick):
    strict = replace(quick, lifecycle=replace(quick.lifecycle, min_frauds=10_000))
    stored(days=5)
    checks.advance_clock(db, quick.split.stream_start + timedelta(days=62))
    assert manage.judge_challenger(db, strict) is None
    checks.advance_clock(db, quick.split.stream_start + timedelta(days=63))
    done = manage.judge_challenger(db, strict)
    assert (done.event, done.champion) == ("rejected", "test-1")
    assert "needed" in details(db)["reason"]


# --- Reasons to retrain ---


def test_drift_starts_a_test_but_never_replaces_the_model(service, db, cfg, monkeypatch):
    start = cfg.split.stream_start
    checks.advance_clock(db, start + timedelta(days=8))
    assert manage.step(db, cfg) == "no reason to retrain"
    db.execute(
        """INSERT INTO drift_reports
               (window_start, window_end, model_version, feature, psi, status, row_count)
           VALUES (%s, %s, 'test-1', 'amount', 0.9, 'alert', 5000)""",
        (start, start + timedelta(days=7)),
    )

    def fake_retrain(conn, cfg, reason):
        return start_test(conn, "test-2", start + timedelta(days=8))

    monkeypatch.setattr(manage, "retrain", fake_retrain)
    assert "drift alert for amount" in manage.step(db, cfg)
    assert manage.step(db, cfg) == "version test-2 is still being tested"
    now = deployment.current(db)
    assert (now.champion, now.challenger) == ("test-1", "test-2")
    # The same alert must not start another training as soon as this test ends.
    deployment.record(db, now, "rejected", "test-1", None)
    assert manage.step(db, cfg) == "no reason to retrain"


def test_a_new_alert_waits_until_28_days_after_the_last_training(service, db, cfg):
    start = cfg.split.stream_start
    checks.advance_clock(db, start + timedelta(days=8))
    now = start_test(db, "test-2", start + timedelta(days=8))
    deployment.record(db, now, "rejected", "test-1", None)
    db.execute(
        """INSERT INTO drift_reports
               (window_start, window_end, model_version, feature, psi, status, row_count)
           VALUES (%s, %s, 'test-1', 'amount', 0.9, 'alert', 5000)""",
        (start + timedelta(days=14), start + timedelta(days=21)),
    )
    checks.advance_clock(db, start + timedelta(days=35))
    assert manage.reason_to_retrain(db, cfg) is None
    checks.advance_clock(db, start + timedelta(days=36))
    assert "drift alert for amount" in manage.reason_to_retrain(db, cfg)


def test_a_silent_model_does_not_need_a_drift_reference(stored, db, quick, loaded, prepared):
    transactions, labels = prepared
    x = build_features(transactions)
    checks.make_reference(db, loaded, x, labels["is_fraud"].to_numpy())
    db.execute("DELETE FROM reference_profiles WHERE model_version <> 'test-1'")
    stored(days=8)
    assert {r["model_version"] for r in checks.run_drift(db, quick)} == {"test-1"}


# --- Real retraining ---


@pytest.fixture
def processed(prepared, quick, tmp_path):
    transactions, labels = prepared
    transactions.write_parquet(tmp_path / "transactions.parquet")
    labels.write_parquet(tmp_path / "labels.parquet")
    before = transactions.filter(pl.col("event_time") < quick.split.stream_start)
    build_features(before).write_parquet(tmp_path / "features.parquet")
    return replace(quick, processed_dir=tmp_path)


def test_training_uses_only_labels_known_at_that_moment(service, db, processed, prepared, rows):
    for row in rows:
        service.post("/score", json=row).raise_for_status()
    now = processed.split.stream_start + timedelta(days=30)
    checks.advance_clock(db, processed.split.stream_end)
    checks.release_labels(db, processed.processed_dir / "labels.parquet", processed)
    # Every label is stored by now, but on day 30 only those from day 23 or earlier were known.
    known = manage.known_rows(db, processed, now)
    assert known["event_time"].max() < now - processed.label_delay
    assert known["event_time"].max() > processed.split.stream_start  # includes live rows
    assert known["transaction_id"].is_unique().all()
    truth = build_features(prepared[0]).join(known.select("transaction_id"), on="transaction_id")
    same = known.select(truth.columns).sort("transaction_id")
    np.testing.assert_array_equal(same.to_numpy(), truth.sort("transaction_id").to_numpy())
    early = manage.known_rows(db, processed, processed.split.stream_start)
    assert early["event_time"].max() < processed.split.stream_start - processed.label_delay


def test_retraining_end_to_end_with_mlflow(processed, loaded, prepared, fresh, db, rows):
    sample = build_features(prepared[0]).select(loaded.model.scorer.features).to_numpy()[:50]
    first = register(processed, loaded.model, sample, {"reason": "first"})
    set_alias(processed, "champion", first)
    with TestClient(create_app(processed)) as client:
        for row in rows[:20]:
            client.post("/score", json=row).raise_for_status()
        checks.advance_clock(db, processed.split.stream_start + timedelta(days=30))
        checks.release_labels(db, processed.processed_dir / "labels.parquet", processed)
        done = manage.retrain(db, processed, "test")
        assert (done.champion, done.challenger) == (first, str(int(first) + 1))
        assert champion_version(processed) == first  # training alone changes nothing
        # No waiting here: `retrain` returns only once the service is scoring with it.
        health = client.get("/health").json()
        assert (health["model_version"], health["silent_version"]) == (first, done.challenger)
        client.post("/score", json=rows[-1]).raise_for_status()
        assert [v for v, _ in answers(db, "silent")] == [done.challenger]
        with pytest.raises(ValueError, match="already being tested"):
            manage.retrain(db, processed, "again")
