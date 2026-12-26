"""Score the payments that Flink prepared.

Kafka may deliver a message twice after a crash. The order below makes that harmless:
save in PostgreSQL, publish the decision, then tell Kafka the messages are done. A repeated
payment is found in PostgreSQL and its saved decision is published again.
"""

import json
import logging
import math
import time
from datetime import datetime

import psycopg
from confluent_kafka import Consumer, Producer
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from driftguard.config import Config
from driftguard.features.core import FEATURES
from driftguard.models.registry import champion_version, load_version
from driftguard.serving.models import Live, ModelKeeper
from driftguard.serving.store import create_tables
from driftguard.streaming.events import DECISIONS, FEATURES_TOPIC, TYPES
from driftguard.streaming.kafka import SEND_AT_ONCE, arrived, finished

log = logging.getLogger(__name__)
COLUMNS = list(TYPES)
SCORED = (
    "transaction_id", "model_version", "role", "score", "threshold", "decision", "reasons",
    "features", "latency_ms",
)  # fmt: skip


def handle(conn: psycopg.Connection, messages: list[dict], live: Live) -> list[dict]:
    """Score and save a batch. Returns one decision per message, new or already saved."""
    unique = {m["transaction_id"]: m for m in messages}
    with conn.transaction():
        saved = {
            row[0]: _decision(*row)
            for row in conn.execute(
                """SELECT transaction_id, score, decision, model_version FROM predictions
                   WHERE role = 'current' AND transaction_id = ANY(%s)""",
                (list(unique),),
            )
        }
        new = [m for id_, m in unique.items() if id_ not in saved]
        if new:
            saved |= _score_and_save(conn, new, live)
    return [saved[m["transaction_id"]] for m in messages]


def _decision(transaction_id: int, score: float, decision: str, version: str) -> dict:
    return {
        "transaction_id": transaction_id,
        "score": score,
        "decision": decision,
        "model_version": version,
    }


def _score_and_save(conn: psycopg.Connection, new: list[dict], live: Live) -> dict[int, dict]:
    values = [
        tuple(math.nan if (v := m["features"][name]) is None else v for name in FEATURES)
        for m in new
    ]
    results = live.current.score_many(values, explain_all=False)
    now = time.time()
    rows = [
        (m["transaction_id"], live.current.version, "current", r["score"], r["threshold"],
         r["decision"], Jsonb(r["reasons"]), Jsonb(r["features"]),
         max(0.0, (now - (m["sent_at"] or now)) * 1000))
        for m, r in zip(new, results, strict=True)
    ]  # fmt: skip
    if live.silent:
        rows += _silent_rows(new, values, live)
    with conn.cursor() as cursor:
        with cursor.copy(f"COPY transactions ({', '.join(COLUMNS)}) FROM STDIN") as copy:
            for m in new:
                moment = datetime.fromisoformat(m["event_time"])
                copy.write_row([moment if c == "event_time" else m[c] for c in COLUMNS])
        with cursor.copy(f"COPY predictions ({', '.join(SCORED)}) FROM STDIN") as copy:
            for row in rows:
                copy.write_row(row)
    return {
        m["transaction_id"]: _decision(
            m["transaction_id"], r["score"], r["decision"], live.current.version
        )
        for m, r in zip(new, results, strict=True)
    }


def _silent_rows(new: list[dict], values: list[tuple[float, ...]], live: Live) -> list[tuple]:
    """What the challenger would have said. Its failure must not stop real decisions."""
    rows = []
    try:
        for m, row in zip(new, values, strict=True):
            started = time.perf_counter()
            score, threshold = live.silent.probability(row), live.silent.model.threshold_
            took = (time.perf_counter() - started) * 1000
            decision = "flag" if live.silent.flags(score) else "allow"
            rows.append((m["transaction_id"], live.silent.version, "silent", score, threshold,
                         decision, Jsonb([]), Jsonb({}), took))  # fmt: skip
    except Exception:
        log.exception("The challenger failed to score a batch")
        return []
    return rows


def run(cfg: Config) -> None:
    """Runs until interrupted. Start more copies to share the partitions between them."""
    consumer = Consumer(
        {
            "bootstrap.servers": cfg.streaming.kafka,
            "group.id": "scoring",
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,  # only after the decisions are saved
            "fetch.wait.max.ms": 10,
            "session.timeout.ms": 10_000,  # a dead worker's share moves to another after this
            **SEND_AT_ONCE,
        }
    )
    producer = Producer(
        {
            "bootstrap.servers": cfg.streaming.kafka,
            "enable.idempotence": True,
            "linger.ms": 0,
            **SEND_AT_ONCE,
        }
    )
    with ConnectionPool(
        cfg.serving.postgres_url, min_size=2, max_size=4, kwargs={"autocommit": True}
    ) as pool:
        with pool.connection() as conn:
            create_tables(conn)
        keeper = ModelKeeper(
            pool,
            lambda version: load_version(cfg, version),
            champion_version(cfg),
            cfg.lifecycle.poll_seconds,
            lambda live: None,
        )
        try:
            consumer.subscribe([FEATURES_TOPIC])
            with keeper:
                print(f"Scoring with model version {keeper.live.current.version}", flush=True)
                while True:
                    _step(consumer, producer, pool, keeper, cfg.streaming.batch_size)
        except KeyboardInterrupt:
            print("Stopped")
        finally:
            consumer.close()


def _step(
    consumer: Consumer, producer: Producer, pool: ConnectionPool, keeper: ModelKeeper, size: int
) -> None:
    batch = arrived(consumer, size, wait=0.5)
    if not batch:
        return
    messages = [json.loads(m.value()) for m in batch]
    with pool.connection() as conn:
        decisions = handle(conn, messages, keeper.live)
    failed = []
    for raw, decision in zip(batch, decisions, strict=True):
        producer.produce(
            DECISIONS,
            json.dumps(decision),
            key=raw.key(),
            on_delivery=lambda error, _: failed.append(error) if error else None,
        )
    if producer.flush(30) or failed:
        raise RuntimeError(f"Could not publish decisions: {failed[:1]}")  # offsets stay put
    # No need to wait. If this is lost, the payments come again and are recognised.
    consumer.commit(offsets=finished(batch), asynchronous=True)
