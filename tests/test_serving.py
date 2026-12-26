"""Live service tests against real PostgreSQL and Redis, in a separate test database.

They are skipped if the databases are not running, unless DRIFTGUARD_REQUIRE_SERVICES is set.
"""

import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import polars as pl
import psycopg
import pytest
import uvicorn
from redis import ConnectionError as RedisDown

from driftguard.features.batch import build_features
from driftguard.features.core import FEATURES
from driftguard.models.onnx_model import TOLERANCE
from driftguard.serving import store
from driftguard.serving.app import create_app
from driftguard.serving.scorer import LoadedModel, Scorer
from driftguard.streaming import replay as replayer


@pytest.fixture
def rows(prepared, cfg):
    """One customer's stream transactions, ready to send."""
    stream = replayer.stream_rows(prepared[0], cfg).filter(pl.col("customer_id") == 3)
    return stream.with_columns(pl.col("event_time").dt.to_string()).to_dicts()


def features_of(db, row) -> dict:
    return db.execute(
        "SELECT features FROM predictions WHERE transaction_id = %s", (row["transaction_id"],)
    ).fetchone()[0]


def expected_features(prepared, row) -> dict:
    built = build_features(prepared[0]).filter(pl.col("transaction_id") == row["transaction_id"])
    return built.fill_nan(None).drop("transaction_id").to_dicts()[0]


def count(db, table) -> int:
    return db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_response_has_everything_and_is_logged(client, db, rows):
    answer = client.post("/score", json=rows[0]).raise_for_status().json()
    assert 0 <= answer["score"] <= 1
    assert answer["decision"] == ("flag" if answer["score"] >= answer["threshold"] else "allow")
    assert answer["model_version"] == "test-1"
    assert len(answer["reasons"]) == 3
    assert answer["repeated"] is False
    saved = db.execute("SELECT score, decision, model_version, role FROM predictions").fetchall()
    assert saved == [(answer["score"], answer["decision"], "test-1", "current")]


@pytest.mark.parametrize("engine", ["xgboost", "onnx"])
def test_replay_over_http_matches_training_features(cfg, loaded, prepared, fresh, engine):
    """The main promise: real HTTP, Redis and PostgreSQL give the training values exactly."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = create_app(cfg, {"test-1": LoadedModel(loaded.model, "test-1", engine)})
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="warning"))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            assert thread.is_alive()
            time.sleep(0.05)
        sent = replayer.stream_rows(prepared[0], cfg)
        first = replayer.replay(sent, f"http://127.0.0.1:{port}", rate=None, workers=6)
        again = replayer.replay(sent, f"http://127.0.0.1:{port}", rate=None, workers=6)
    finally:
        server.should_exit = True
        thread.join()
    assert first["new"] == again["repeated"] == sent.height
    result = replayer.check_live(cfg, prepared[0], loaded)
    assert result["transactions"] == sent.height
    assert result["rows_with_different_features"] == 0
    assert result["different_decisions"] == 0
    assert result["largest_score_difference"] < (1e-12 if engine == "xgboost" else TOLERANCE)


def test_repeating_a_request_changes_nothing(client, db, rows, prepared):
    first = client.post("/score", json=rows[0]).json()
    second = client.post("/score", json=rows[0]).json()
    assert second == {**first, "repeated": True}
    assert count(db, "transactions") == count(db, "predictions") == 1
    client.post("/score", json=rows[1]).raise_for_status()
    assert features_of(db, rows[1]) == expected_features(prepared, rows[1])


def test_same_request_sent_20_times_at_once_is_scored_once(client, db, rows):
    with ThreadPoolExecutor(20) as pool:
        answers = list(pool.map(lambda _: client.post("/score", json=rows[0]).json(), range(20)))
    assert sum(not a["repeated"] for a in answers) == 1
    assert len({a["score"] for a in answers}) == 1
    assert count(db, "transactions") == 1


def test_simultaneous_payments_by_one_customer_all_count(client, db, rows):
    burst = [{**rows[-1], "transaction_id": 10**9 + i} for i in range(15)]
    with ThreadPoolExecutor(15) as pool:
        codes = list(pool.map(lambda r: client.post("/score", json=r).status_code, burst))
    assert codes == [200] * 15
    seen = db.execute("SELECT (features->>'tx_last_hour')::float FROM predictions").fetchall()
    first = min(v for (v,) in seen)
    assert sorted(v for (v,) in seen) == [first + i for i in range(15)]


@pytest.mark.parametrize("change", [{"amount": 1.23}, {"customer_id": 4}, {"city": "Rome"}])
def test_reusing_an_id_with_other_details_is_refused(client, db, rows, change):
    client.post("/score", json=rows[0]).raise_for_status()
    assert client.post("/score", json={**rows[0], **change}).status_code == 409
    assert count(db, "transactions") == 1


def test_older_transaction_is_refused(client, db, rows):
    client.post("/score", json=rows[5]).raise_for_status()
    assert client.post("/score", json=rows[0]).status_code == 409
    assert count(db, "transactions") == 1


@pytest.mark.parametrize(
    "change",
    [{"amount": "lots"}, {"channel": "Cheque"}, {"event_time": "soon"}, {"extra": 1}],
)
def test_bad_input_is_rejected(client, rows, change):
    assert client.post("/score", json={**rows[0], **change}).status_code == 422


def test_crash_after_saving_does_not_lose_history(client, db, rows, prepared, monkeypatch):
    """The transaction reached PostgreSQL, but the process died before updating Redis."""
    client.post("/score", json=rows[0]).raise_for_status()  # Redis now holds a copy
    with monkeypatch.context() as patch:
        patch.setattr(store, "save", lambda *_: None)
        client.post("/score", json=rows[1]).raise_for_status()
    client.post("/score", json=rows[2]).raise_for_status()
    assert features_of(db, rows[2]) == expected_features(prepared, rows[2])


def test_crash_before_saving_can_be_retried(client, db, rows, prepared, monkeypatch):
    def crash(*_):
        raise psycopg.OperationalError("lost connection")

    with monkeypatch.context() as patch:
        patch.setattr(Scorer, "_write", crash)
        assert client.post("/score", json=rows[0]).status_code == 503
    assert count(db, "transactions") == 0
    assert client.post("/score", json=rows[0]).json()["repeated"] is False
    client.post("/score", json=rows[1]).raise_for_status()
    assert features_of(db, rows[1]) == expected_features(prepared, rows[1])


def test_losing_all_redis_data_changes_nothing(client, db, redis, rows, prepared):
    for row in rows[:5]:
        client.post("/score", json=row).raise_for_status()
        for key in redis.scan_iter(f"{store.KEY}*"):
            redis.delete(key)
    for row in rows[:5]:
        assert features_of(db, row) == expected_features(prepared, row)


def test_redis_outage_gives_a_retryable_error_and_saves_nothing(client, db, rows, monkeypatch):
    def down(*_):
        raise RedisDown("no redis")

    with monkeypatch.context() as patch:
        patch.setattr(client.app.state.scorer.redis, "get", down)
        response = client.post("/score", json=rows[0])
    assert (response.status_code, response.headers["Retry-After"]) == (503, "1")
    assert count(db, "transactions") == 0
    assert client.post("/score", json=rows[0]).status_code == 200


def test_health(client):
    expected = {"status": "ok", "model_version": "test-1", "silent_version": None}
    assert client.get("/health").json() == expected


def test_seeding_never_deletes_transactions_without_reset(client, cfg, redis, rows, prepared, db):
    client.post("/score", json=rows[0]).raise_for_status()
    with pytest.raises(ValueError, match="--reset"):
        replayer.seed(cfg, prepared[0], redis, reset=False)
    assert count(db, "transactions") == 1


def test_reasons_add_up_to_the_score(loaded, prepared):
    x = build_features(prepared[0]).select(FEATURES).to_numpy()[:200]
    parts = loaded.model.scorer.contributions(x)
    margin = loaded.model.scorer.margin(np.asarray(x, np.float32))
    np.testing.assert_allclose(parts.sum(axis=1), margin, atol=1e-4)


def test_a_slow_service_cannot_hide_its_delay(prepared, cfg, monkeypatch):
    """One worker, 100 requests/s wanted, 50 ms each: later requests wait longer and longer."""

    class Answer:
        def json(self):
            return {"repeated": False, "decision": "allow"}

    def slow(*_):
        time.sleep(0.05)
        return Answer()

    monkeypatch.setattr(replayer, "send", slow)
    result = replayer.replay(
        replayer.stream_rows(prepared[0], cfg).head(20), "http://unused", 100, 1
    )
    assert result["p99_ms"] > 500  # counting from sending would say about 50


@pytest.mark.parametrize("status", [502, 503, 504])
def test_the_client_retries_when_a_copy_of_the_service_stops(status, monkeypatch):
    monkeypatch.setattr(replayer.time, "sleep", lambda _: None)
    answers = iter([httpx.Response(status), httpx.Response(200, json={"decision": "allow"})])
    transport = httpx.MockTransport(lambda request: next(answers))
    with httpx.Client(transport=transport, base_url="http://test") as client:
        assert replayer.send(client, {"transaction_id": 1}).status_code == 200


def test_the_client_does_not_retry_real_errors():
    asked = []
    transport = httpx.MockTransport(lambda request: asked.append(1) or httpx.Response(409))
    with httpx.Client(transport=transport, base_url="http://test") as client:
        with pytest.raises(httpx.HTTPStatusError):
            replayer.send(client, {"transaction_id": 1})
    assert len(asked) == 1
