"""The streaming path without Kafka or Flink: the functions they call are tested directly."""

import json
import math
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from psycopg_pool import ConnectionPool

from driftguard.data.load import ORDER
from driftguard.feature_store import export
from driftguard.feature_store.transform import payment_features
from driftguard.feature_store.writer_rows import tables
from driftguard.features.batch import build_features
from driftguard.features.core import FEATURES, CustomerState
from driftguard.serving.models import Live
from driftguard.streaming import replay as replayer
from driftguard.streaming import worker
from driftguard.streaming.events import history_message, payment_message, process
from driftguard.streaming.replay import FIELDS
from driftguard.streaming.worker import handle


def through_flink(rows: pl.DataFrame, memory: dict[str, str]) -> tuple[list[dict], list[dict]]:
    """What the Flink job does, with a dict in place of its keyed state."""
    answers, refusals = [], []
    for row in rows.select(FIELDS).iter_rows(named=True):
        key = str(row["customer_id"])
        state, answer, refusal = process(memory.get(key), key, payment_message(row, 1.0))
        if state:
            memory[key] = state
            answers.append(json.loads(answer))
        else:
            refusals.append(json.loads(refusal))
    return answers, refusals


def matrix(answers: list[dict]) -> np.ndarray:
    return np.array(
        [[math.nan if (v := a["features"][f]) is None else v for f in FEATURES] for a in answers]
    )


@pytest.fixture(scope="module")
def crowded(prepared) -> pl.DataFrame:
    """Several payments by one customer in the same minute, as in the real data."""
    return prepared[0].with_columns(pl.col("event_time").dt.truncate("6h")).sort(ORDER)


def test_stream_gives_exactly_the_training_features(prepared, cfg):
    transactions = prepared[0]
    start = cfg.split.stream_start
    states: dict[int, CustomerState] = {}
    build_features(transactions.filter(pl.col("event_time") < start), states)
    memory = {}
    for customer, state in states.items():
        memory[str(customer)] = process(
            None, str(customer), history_message(customer, state.to_json())
        )[0]
    rows = replayer.stream_rows(transactions, cfg)
    answers, refusals = through_flink(rows, memory)
    expected = build_features(transactions).filter(
        pl.col("transaction_id").is_in(rows["transaction_id"].implode())
    )
    assert refusals == []
    assert [a["transaction_id"] for a in answers] == expected["transaction_id"].to_list()
    np.testing.assert_array_equal(matrix(answers), expected.select(FEATURES).to_numpy())


def test_a_repeated_payment_is_not_counted_twice(crowded):
    one = crowded.filter(pl.col("customer_id") == 3).head(40)
    once, _ = through_flink(one, {})
    twice = pl.concat([one.with_row_index("n"), one.with_row_index("n")]).sort(
        "n", maintain_order=True
    )
    again, refused = through_flink(twice.drop("n"), {})
    assert again == once
    assert len(refused) == one.height


def test_payments_resent_later_are_refused(crowded):
    one = crowded.filter(pl.col("customer_id") == 3).head(40)
    answers, refused = through_flink(pl.concat([one, one]), {})
    assert len(answers) == len(refused) == one.height


@pytest.mark.parametrize(
    "change",
    [{"amount": "9"}, {"amount": math.nan}, {"amount": True}, {"channel": "Cheque"},
     {"event_time": "soon"}, {"event_time": "2020-01-01T00:00:00+00:00"}, {"mcc": None},
     {"customer_id": 99}, {"kind": "other"}],
)  # fmt: skip
def test_bad_messages_are_set_aside_and_never_crash(prepared, change):
    row = prepared[0].select(FIELDS).row(0, named=True)
    message = json.loads(payment_message(row, 1.0)) | change
    state, answer, refusal = process(None, str(row["customer_id"]), json.dumps(message))
    assert state is None and answer is None
    assert json.loads(refusal)["message"] == json.dumps(message)


@pytest.mark.parametrize("text", ["", "not json", "[]", "null", "3", '{"customer_id": 1}'])
def test_unreadable_messages_are_set_aside(text):
    assert process(None, "1", text)[2] is not None


# --- Feast: looking up a dated history must equal walking through the payments ---


def look_up(transactions: pl.DataFrame, moment: str) -> pl.DataFrame:
    """The join Feast does: the newest row at or before `moment`."""
    history = export.build_tables(transactions)
    found = export.requests(transactions)
    if moment == "event_time":  # as if nobody had thought about payments in the same minute
        plain = pl.col("recorded_at").dt.truncate("1m")
        history = {name: table.with_columns(plain) for name, table in history.items()}
    found = found.sort(moment)
    for name, keys in (
        ("customer_history", []), ("customer_merchant", ["merchant_id"]),
        ("customer_place", ["place"]),
    ):  # fmt: skip
        found = found.join_asof(
            history[name].sort("recorded_at"),
            left_on=moment,
            right_on="recorded_at",
            by=["customer_id", *keys],
            check_sortedness=False,
        ).drop("recorded_at")
    columns = found.to_dict(as_series=False)
    return pl.DataFrame(
        {"transaction_id": columns["transaction_id"], **payment_features(columns)}
    ).sort("transaction_id")


def test_dated_lookup_equals_training_features(crowded):
    assert crowded.group_by("customer_id", "event_time").len()["len"].max() > 2
    expected = build_features(crowded).sort("transaction_id")
    found = look_up(crowded, "looked_up_at")
    np.testing.assert_array_equal(
        found.select(FEATURES).to_numpy(), expected.select(FEATURES).to_numpy()
    )


def test_plain_payment_times_would_leak_the_payment_itself(crowded):
    """With the obvious join every payment has already visited its own merchant."""
    assert look_up(crowded, "event_time")["is_new_merchant"].max() == 0


def test_live_and_offline_feast_rows_agree(crowded):
    answers, _ = through_flink(crowded, {})
    live = tables(answers)
    offline = export.build_tables(crowded)
    moment = pl.col("recorded_at").str.to_datetime("%Y-%m-%dT%H:%M:%S%.6f", time_unit="us")
    keys = {"customer_history": [], "customer_merchant": ["merchant_id"],
            "customer_place": ["place"]}  # fmt: skip
    for name, extra in keys.items():
        table = pl.DataFrame(live[name], infer_schema_length=None).with_columns(moment)
        by = ["customer_id", *extra]
        if extra:  # live rows repeat every visit; only the first one matters
            table = table.group_by(by).agg(pl.all().exclude(by).sort_by("recorded_at").first())
        want = offline[name].sort("recorded_at", *by)
        assert table.select(want.columns).sort("recorded_at", *by).equals(want)


# --- the scoring worker ---


@pytest.fixture
def messages(prepared, cfg):
    return through_flink(replayer.stream_rows(prepared[0], cfg).head(60), {})[0]


def count(db, table: str) -> int:
    return db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_worker_scores_like_the_service_and_only_once(fresh, db, loaded, messages):
    live = Live(1, loaded, None)
    first = handle(db, messages[:40], live)
    again = handle(db, messages[20:] + messages[-1:], live)  # overlaps, and repeats inside
    assert first[20:] == again[:20]
    explained = db.execute(
        "SELECT decision, jsonb_array_length(reasons) FROM predictions GROUP BY 1, 2"
    ).fetchall()
    assert set(explained) <= {("flag", 3), ("allow", 0)}
    assert count(db, "transactions") == count(db, "predictions") == 60
    for message, decision in zip(messages[:40], first, strict=True):
        alone = loaded.score(matrix([message])[0])
        assert (decision["score"], decision["decision"]) == (alone["score"], alone["decision"])


def test_failed_batch_saves_nothing(fresh, db, loaded, messages, monkeypatch):
    messages[5]["event_time"] = "soon"
    with pytest.raises(ValueError):
        handle(db, messages, Live(1, loaded, None))
    assert count(db, "transactions") == count(db, "predictions") == 0


def test_challenger_scores_silently_and_may_fail(fresh, db, loaded, messages):
    from dataclasses import replace

    challenger = replace(loaded, version="test-2")
    decisions = handle(db, messages[:10], Live(1, loaded, challenger))
    assert {d["model_version"] for d in decisions} == {"test-1"}
    roles = db.execute("SELECT role, count(*) FROM predictions GROUP BY 1 ORDER BY 1").fetchall()
    assert roles == [("current", 10), ("silent", 10)]
    broken = replace(loaded, version="test-3")
    broken.probability = lambda values: 1 / 0
    handle(db, messages[10:20], Live(2, loaded, broken))
    assert count(db, "transactions") == 20


class FakeMessage:
    def __init__(self, offset: int, part: int, content: dict):
        self._offset, self._part, self._content = offset, part, content

    def topic(self):
        return "payment-features"

    def partition(self):
        return self._part

    def offset(self):
        return self._offset

    def key(self):
        return b"1"

    def value(self):
        return json.dumps(self._content).encode()

    def error(self):
        return None


class FakeKafka:
    """Records the order of what the worker does. `broken` makes publishing fail."""

    def __init__(self, waiting: list, broken: bool = False):
        self.waiting, self.broken, self.log = waiting, broken, []

    def poll(self, _):
        return self.waiting.pop(0) if self.waiting else None

    def produce(self, *_, **__):
        self.log.append("publish")

    def flush(self, _):
        self.log.append("flush")
        return int(self.broken)

    def commit(self, offsets, asynchronous):
        self.log.append({(p.partition, p.offset) for p in offsets})


@pytest.mark.parametrize("broken", [False, True])
def test_only_published_payments_are_marked_as_done(fresh, cfg, loaded, messages, broken):
    kafka = FakeKafka([FakeMessage(10 + i, i % 2, m) for i, m in enumerate(messages[:7])], broken)
    keeper = SimpleNamespace(live=Live(1, loaded, None))
    with ConnectionPool(cfg.serving.postgres_url, kwargs={"autocommit": True}) as pool:
        if broken:
            with pytest.raises(RuntimeError):
                worker._step(kafka, kafka, pool, keeper, size=5)
            assert kafka.log == ["publish"] * 5 + ["flush"]  # nothing marked, so it is repeated
        else:
            worker._step(kafka, kafka, pool, keeper, size=5)
            # Messages 15 and 16 are waiting, and must not be included.
            assert kafka.log == ["publish"] * 5 + ["flush", {(0, 15), (1, 14)}]
