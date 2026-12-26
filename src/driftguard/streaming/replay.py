"""Send later transactions to the API as if they were happening now."""

import math
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Event

import httpx
import numpy as np
import polars as pl
import psycopg

from driftguard.config import Config
from driftguard.data.load import ORDER
from driftguard.data.split import period
from driftguard.features.batch import build_features
from driftguard.features.compare import compare
from driftguard.features.core import FEATURES, CustomerState
from driftguard.serving.scorer import LoadedModel
from driftguard.serving.store import KEY, create_tables

FIELDS = [
    "transaction_id", "customer_id", "card_id", "event_time", "amount",
    "merchant_id", "mcc", "city", "state", "channel",
]  # fmt: skip


def stream_rows(transactions: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    return period(transactions, cfg.split, "stream").sort(ORDER).select(FIELDS)


def seed(cfg: Config, transactions: pl.DataFrame, redis, reset: bool) -> int:
    """Store each customer's history as it stood when the stream begins."""
    with psycopg.connect(cfg.serving.postgres_url) as conn:
        create_tables(conn)
        if conn.execute("SELECT EXISTS (SELECT 1 FROM transactions)").fetchone()[0] and not reset:
            raise ValueError("Transactions are already stored. Use --reset to delete them.")
        states: dict[int, CustomerState] = {}
        build_features(transactions.filter(pl.col("event_time") < cfg.split.stream_start), states)
        conn.execute(
            "TRUNCATE reviews, labels, predictions, transactions, customer_snapshots, stream_clock,"
            " drift_reports, performance_reports"
        )
        # Models trained during the stream have seen its future, so start again without them.
        conn.execute("DELETE FROM deployments WHERE id > (SELECT min(id) FROM deployments)")
        with conn.cursor().copy("COPY customer_snapshots (customer_id, state) FROM STDIN") as copy:
            for customer, state in states.items():
                copy.write_row((customer, state.to_json()))
    # After the commit: Redis copies made from the old data are now wrong.
    for key in redis.scan_iter(f"{KEY}*", count=1000):
        redis.delete(key)
    return len(states)


def not_yet_sent(rows: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Continue where earlier replays stopped, even if one was interrupted."""
    with psycopg.connect(cfg.serving.postgres_url) as conn:
        stored = [r[0] for r in conn.execute("SELECT transaction_id FROM transactions")]
    return rows.join(
        pl.DataFrame({"transaction_id": stored}, schema={"transaction_id": pl.Int64}),
        on="transaction_id",
        how="anti",
        maintain_order="left",
    )


def replay(
    rows: pl.DataFrame,
    url: str,
    rate: float | None,
    workers: int,
    on_progress: Callable[[datetime], None] = lambda moment: None,
) -> dict:
    """Each customer belongs to one worker, so their transactions stay in order.

    Workers finish each simulated day together. `on_progress` can then safely be told that
    everything before that moment has been sent.
    """
    due = np.arange(rows.height) / rate if rate else np.zeros(rows.height)
    rows = rows.with_columns(pl.Series("due", due))
    days = rows.with_columns(_day=pl.col("event_time").dt.date()).partition_by(
        "_day", maintain_order=True, include_key=False
    )
    stop = Event()

    def work(index: int) -> tuple[list[float], Counter]:
        times, counts = [], Counter()
        mine = today.filter(pl.col("customer_id") % workers == index)
        with httpx.Client(base_url=url, timeout=15) as client:
            for row in mine.iter_rows(named=True):
                if stop.is_set():
                    break
                target = begin + row.pop("due")
                if (wait := target - time.perf_counter()) > 0:
                    time.sleep(wait)
                # With a fixed rate, count from when the request was due. Counting from when it
                # was sent would hide the wait that a slow service causes for the next request.
                sent = target if rate else time.perf_counter()
                try:
                    response = send(client, row)
                except Exception:
                    stop.set()  # skipping one would leave a hole in the customer's history
                    raise
                times.append((time.perf_counter() - sent) * 1000)
                answer = response.json()
                counts["repeated" if answer["repeated"] else "new"] += 1
                counts[answer["decision"]] += 1
        return times, counts

    begin = time.perf_counter()
    results = []
    with ThreadPoolExecutor(workers) as executor:
        for number, day in enumerate(days, start=1):
            last = day["event_time"].max()
            today = day.with_columns(pl.col("event_time").dt.to_string())
            results += executor.map(work, range(workers))
            midnight = datetime.combine(last.date(), datetime.min.time()) + timedelta(days=1)
            on_progress(midnight if number < len(days) else last)
    seconds = time.perf_counter() - begin
    times = np.concatenate([np.array(t) for t, _ in results])
    p50, p95, p99 = np.percentile(times, [50, 95, 99])
    totals = sum((c for _, c in results), Counter())
    return {
        "sent": len(times),
        **{k: totals[k] for k in ("new", "repeated", "flag", "allow")},
        "seconds": seconds,
        "per_second": len(times) / seconds,
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
    }


def send(client: httpx.Client, row: dict, attempts: int = 5) -> httpx.Response:
    """Retry temporary failures. This cannot double-count, because scoring is once only."""
    for attempt in range(attempts):
        try:
            response = client.post("/score", json=row)
            # 502 and 504 come from a load balancer whose copy of the service just stopped.
            if response.status_code not in (502, 503, 504):
                response.raise_for_status()
                return response
        except httpx.TransportError:
            if attempt == attempts - 1:
                raise
        time.sleep(0.2 * 2**attempt)
    raise RuntimeError("The scoring service is still unavailable after several retries")


def check_live(cfg: Config, transactions: pl.DataFrame, loaded: LoadedModel) -> dict:
    """Recalculate features and scores offline and compare them with what was served."""
    with psycopg.connect(cfg.serving.postgres_url) as conn:
        states = {
            customer: CustomerState.from_json(state)
            for customer, state in conn.execute("SELECT customer_id, state FROM customer_snapshots")
        }
        served = conn.execute(
            """SELECT transaction_id, score, features, decision FROM predictions
               WHERE role = 'current' AND model_version = %s ORDER BY transaction_id""",
            (loaded.version,),
        ).fetchall()
        stored = {r[0] for r in conn.execute("SELECT transaction_id FROM transactions")}
    if not served:
        raise ValueError("Nothing has been scored yet. Run `driftguard replay` first.")
    rows = transactions.filter(pl.col("transaction_id").is_in(list(stored)))
    offline = build_features(rows, states).sort("transaction_id")
    offline = offline.filter(pl.col("transaction_id").is_in([r[0] for r in served]))
    if offline["transaction_id"].to_list() != [r[0] for r in served]:
        raise ValueError("Some scored transactions are not in the dataset")
    live = np.array([[math.nan if r[2][f] is None else r[2][f] for f in FEATURES] for r in served])
    batch = offline.select(FEATURES).to_numpy()
    used = [FEATURES.index(f) for f in loaded.model.scorer.features]
    scores = loaded.model.predict_proba(batch[:, used])[:, 1]
    return {
        **compare(live, batch),
        "largest_score_difference": float(np.abs(scores - [r[1] for r in served]).max()),
        "different_decisions": int(
            ((scores >= loaded.model.threshold_) != [r[3] == "flag" for r in served]).sum()
        ),
    }
