"""Send payments to Kafka and wait for the decisions."""

import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from uuid import uuid4

import numpy as np
import polars as pl
import psycopg
from confluent_kafka import Consumer, Producer, TopicPartition
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from driftguard.config import Config
from driftguard.streaming.events import (
    DECISIONS,
    PAYMENTS,
    REFUSED,
    history_message,
    payment_message,
)
from driftguard.streaming.kafka import SEND_AT_ONCE, arrived


def create_database(cfg: Config) -> None:
    name = conninfo_to_dict(cfg.serving.postgres_url)["dbname"]
    admin = make_conninfo(cfg.serving.postgres_url, dbname="postgres")
    with psycopg.connect(admin, autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone():
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


def _producer(cfg: Config) -> Producer:
    return Producer(
        {
            "bootstrap.servers": cfg.streaming.kafka,
            "enable.idempotence": True,  # a network retry cannot add or reorder messages
            "linger.ms": 1,
            **SEND_AT_ONCE,
            "queue.buffering.max.messages": 1_000_000,
        }
    )


def _send(producer: Producer, customer_id: int, text: str) -> None:
    while True:
        try:
            producer.produce(PAYMENTS, text, key=str(customer_id))
            return
        except BufferError:
            producer.poll(0.1)


def send_histories(cfg: Config) -> int:
    """Give Flink each customer's history from before the stream."""
    producer = _producer(cfg)
    with psycopg.connect(cfg.serving.postgres_url) as conn:
        rows = conn.execute("SELECT customer_id, state FROM customer_snapshots").fetchall()
    for customer, state in rows:
        _send(producer, customer, history_message(customer, state))
    if producer.flush(60):
        raise ValueError("Kafka did not accept every customer history")
    return len(rows)


@contextmanager
def sending(cfg: Config) -> Iterator[Callable[[dict], None]]:
    """Publish payments one at a time, stamped with the current time."""
    producer = _producer(cfg)

    def send(row: dict) -> None:
        _send(producer, row["customer_id"], payment_message(row, time.time()))
        producer.poll(0)

    try:
        yield send
    finally:  # also after an error: what was handed over must still arrive
        left = producer.flush(60)
    if left:
        raise ValueError("Kafka did not accept every payment")


def wait_until_stored(conn: psycopg.Connection, ids: list[int], patience: float = 60) -> None:
    deadline = time.monotonic() + patience
    while True:
        stored = conn.execute(
            "SELECT count(*) FROM transactions WHERE transaction_id = ANY(%s)", (ids,)
        ).fetchone()[0]
        if stored == len(ids):
            return
        if time.monotonic() > deadline:
            raise ValueError(f"Only {stored:,} of {len(ids):,} payments were scored")
        time.sleep(0.5)


def send_and_wait(rows: pl.DataFrame, cfg: Config, rate: float | None, patience: float) -> dict:
    """Send payments, then collect every decision. Delay counts from when each was due."""
    consumer = Consumer(
        {
            "bootstrap.servers": cfg.streaming.kafka,
            "group.id": f"watch-{uuid4()}",
            "enable.auto.commit": False,
            "fetch.wait.max.ms": 5,
            **SEND_AT_ONCE,
        }
    )
    try:
        # Exact starting positions, fixed before sending. Joining a group instead starts "around
        # now", which missed a few early decisions.
        places = [
            TopicPartition(topic, part)
            for topic in (DECISIONS, REFUSED)
            for part in consumer.list_topics(topic, timeout=10).topics[topic].partitions
        ]
        for place in places:
            place.offset = consumer.get_watermark_offsets(place, timeout=10)[1]
        consumer.assign(places)
        return _run(rows, cfg, consumer, rate, patience)
    finally:
        consumer.close()


def _run(
    rows: pl.DataFrame, cfg: Config, consumer: Consumer, rate: float | None, patience: float
) -> dict:
    producer = _producer(cfg)
    due: dict[int, float] = {}
    delays, repeated, refused, flags = {}, 0, [], 0
    begin, epoch = time.perf_counter() + 0.2, time.time() + 0.2
    waiting = iter(rows.iter_rows(named=True))
    row, sent, last_answer = next(waiting), 0, time.monotonic()
    while row is not None or len(delays) + len(refused) < rows.height:
        while row is not None:
            offset = sent / rate if rate else time.perf_counter() - begin
            if rate and begin + offset > time.perf_counter():
                break
            if sent - len(delays) - len(refused) > 50_000:
                break  # do not let an unlimited sender fill the memory
            due[row["transaction_id"]] = begin + offset
            _send(producer, row["customer_id"], payment_message(row, epoch + offset))
            sent, row = sent + 1, next(waiting, None)
            if sent % 200 == 0:
                break  # look for answers now and then
        producer.poll(0)
        for message in arrived(consumer, 1000, wait=0 if row is not None else 0.05):
            content, last_answer = json.loads(message.value()), time.monotonic()
            if message.topic() == REFUSED:
                refused.append(content["reason"])
                continue
            id_ = content["transaction_id"]
            if id_ in delays:
                repeated += 1
            elif id_ in due:
                delays[id_] = (time.perf_counter() - due[id_]) * 1000
                flags += content["decision"] == "flag"
        if time.monotonic() - last_answer > patience:
            raise ValueError(
                f"No decision for {patience:.0f}s; {sent - len(delays) - len(refused):,} missing. "
                "Are the Flink job and `driftguard stream-score` running?"
            )
    seconds = time.perf_counter() - begin
    p50, p95, p99 = np.percentile(list(delays.values()) or [0], [50, 95, 99])
    return {
        "sent": sent,
        "decided": len(delays),
        "refused": len(refused),
        "decisions_seen_twice": repeated,
        "flag": flags,
        "seconds": seconds,
        "per_second": sent / seconds,
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "max_ms": float(max(delays.values(), default=0)),
    }
