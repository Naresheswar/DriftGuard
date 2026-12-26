"""The review page: what is shown, how decisions are saved, and how training uses them."""

from datetime import timedelta

import polars as pl
import pytest

from driftguard.features.batch import build_features
from driftguard.features.core import FEATURES
from driftguard.lifecycle.retrain import fit_challenger, held_out
from driftguard.models.fraud_model import FraudModel, XgboostScorer
from driftguard.monitoring import checks
from driftguard.streaming import replay as replayer


@pytest.fixture
def paid(client, prepared, cfg) -> list[dict]:
    """Payments scored by the real service, with the answers it gave."""
    rows = replayer.stream_rows(prepared[0], cfg).head(80).to_dicts()
    for row in rows:
        row["event_time"] = row["event_time"].isoformat()
        answer = client.post("/score", json=row)
        assert answer.status_code == 200
        row["score"] = answer.json()["score"]
    return rows


def queue(client, order="uncertain") -> list[dict]:
    return client.get(f"/review/queue?limit=100&order={order}").json()["payments"]


def test_page_opens(client):
    page = client.get("/review")
    assert page.status_code == 200
    assert "Payment review" in page.text


def test_orders(client, paid):
    risky = queue(client, "riskiest")
    assert risky[0]["score"] == max(p["score"] for p in risky)
    unsure = [abs(p["score"] - p["threshold"]) for p in queue(client)]
    assert unsure[0] == min(unsure)
    ids = [p["transaction_id"] for p in queue(client, "random")]
    assert ids == [p["transaction_id"] for p in queue(client, "random")]
    assert sorted(ids) == sorted(p["transaction_id"] for p in risky)
    assert all(len(p["reasons"]) == 3 for p in risky)
    assert client.get("/review/queue?order=score;drop").status_code == 422


def test_decision_becomes_a_label_and_leaves_the_queue(client, db, paid):
    first = queue(client)[0]["transaction_id"]
    path = f"/review/{first}"
    assert client.put(path, json={"is_fraud": True}).json()["reviewed"] == {"fraud": 1, "honest": 0}
    assert first not in [p["transaction_id"] for p in queue(client)]
    saved = db.execute("SELECT transaction_id, is_fraud, source FROM labels").fetchall()
    assert saved == [(int(first), True, "analyst")]
    # A second thought replaces the first one.
    client.put(path, json={"is_fraud": False})
    assert db.execute("SELECT is_fraud FROM labels").fetchall() == [(False,)]
    client.delete(path)
    assert first in [p["transaction_id"] for p in queue(client)]
    assert db.execute("SELECT count(*) FROM reviews").fetchone() == (0,)


def test_bad_decisions_are_refused(client, paid):
    assert client.put("/review/999999999", json={"is_fraud": True}).status_code == 409
    known = queue(client)[0]["transaction_id"]
    assert client.put(f"/review/{known}", json={"is_fraud": "maybe"}).status_code == 422


def test_the_true_result_replaces_the_analysts(client, db, cfg, prepared, paid, tmp_path):
    file = tmp_path / "labels.parquet"
    prepared[1].write_parquet(file)
    wrong = queue(client)[0]["transaction_id"]
    truth = prepared[1].filter(pl.col("transaction_id") == int(wrong))["is_fraud"][0]
    client.put(f"/review/{wrong}", json={"is_fraud": not truth})
    latest = db.execute("SELECT max(event_time) FROM transactions").fetchone()[0]
    checks.advance_clock(db, latest + timedelta(days=8))
    assert checks.release_labels(db, file, cfg) == len(paid)
    row = db.execute("SELECT is_fraud, source FROM labels WHERE transaction_id = %s", (wrong,))
    assert row.fetchone() == (truth, "bank")
    assert db.execute("SELECT is_fraud FROM reviews").fetchone() == (not truth,)
    assert client.put(f"/review/{wrong}", json={"is_fraud": True}).status_code == 409
    client.delete(f"/review/{wrong}")  # must not remove a true result
    assert db.execute("SELECT count(*) FROM labels").fetchone() == (len(paid),)


def test_training_fits_reviews_but_never_calibrates_on_them(prepared, cfg, monkeypatch):
    from dataclasses import replace

    transactions, labels = prepared
    rows = (
        transactions.select("transaction_id", "customer_id", "event_time")
        .join(build_features(transactions), on="transaction_id")
        .join(labels.select("transaction_id", "is_fraud"), on="transaction_id")
    )
    limits = replace(cfg.lifecycle, min_calibration_frauds=1, calibration_frauds=5)
    small = replace(cfg, lifecycle=limits)
    champion = XgboostScorer(FEATURES, {"n_estimators": 2})
    seen = {}
    fit, calibrate = FraudModel.fit, FraudModel.calibrate

    def spy_fit(self, x, y, **kwargs):
        seen["fit"] = len(y)
        return fit(self, x, y, **kwargs)

    def spy_calibrate(self, x, y, *rest):
        seen["calibrate"] = len(y)
        return calibrate(self, x, y, *rest)

    monkeypatch.setattr(FraudModel, "fit", spy_fit)
    monkeypatch.setattr(FraudModel, "calibrate", spy_calibrate)
    old, reviewed = rows.head(4000), rows.tail(100)
    fit_challenger(old, champion, small)
    before = dict(seen)
    fit_challenger(old, champion, small, reviewed)
    aside = held_out(old["customer_id"], limits.holdout_customers, cfg.training.seed)
    others = old["customer_id"].filter(aside).unique().to_list()
    usable = reviewed.filter(~pl.col("customer_id").is_in(others)).height
    assert 0 < usable < 100
    assert seen == {"fit": before["fit"] + usable, "calibrate": before["calibrate"]}
