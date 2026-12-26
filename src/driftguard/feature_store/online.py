"""Ask Feast for live features, the way a request-time service would."""

import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter, sleep

import httpx
import numpy as np
import polars as pl

from driftguard.feature_store.export import requests
from driftguard.features.compare import compare
from driftguard.features.core import FEATURES

ASK = (
    "customer_id", "merchant_id", "place", "paid_at", "paid_amount", "paid_mcc", "paid_channel",
)  # fmt: skip


def ask(client: httpx.Client, row: dict) -> tuple[float, ...]:
    body = {
        "features": [f"payment_features:{name}" for name in FEATURES],
        "entities": {name: [row[name]] for name in ASK},
    }
    answer = client.post("/get-online-features", json=body).raise_for_status().json()
    found = dict(zip(answer["metadata"]["feature_names"], answer["results"], strict=True))
    values = [found[name]["values"][0] for name in FEATURES]
    return tuple(math.nan if v in (None, "NaN") else float(v) for v in values)


def ask_then_send(
    rows: pl.DataFrame, url: str, rate: float, send: Callable[[dict], None], workers: int = 32
) -> dict:
    """Like a service would: look up the history, answer, then publish the payment.

    Each customer belongs to one worker, so their payments stay in order. Delay counts from
    when the payment was due.
    """
    todo = rows.with_columns(due=pl.int_range(pl.len()) / rate).join(
        requests(rows).drop("customer_id", "merchant_id", "event_time"), on="transaction_id"
    )
    values: dict[int, tuple[float, ...]] = {}
    begin = perf_counter() + 0.5

    def work(index: int) -> list[float]:
        delays = []
        with httpx.Client(base_url=url, timeout=15) as client:
            mine = todo.filter(pl.col("customer_id") % workers == index)
            for row in mine.iter_rows(named=True):
                due = begin + row["due"]
                if (wait := due - perf_counter()) > 0:
                    sleep(wait)
                values[row["transaction_id"]] = ask(client, row)
                delays.append((perf_counter() - due) * 1000)
                send({name: row[name] for name in rows.columns})
        return delays

    with ThreadPoolExecutor(workers) as pool:
        delays = [delay for part in pool.map(work, range(workers)) for delay in part]
    seconds = perf_counter() - begin
    p50, p95, p99 = np.percentile(delays, [50, 95, 99])
    return {
        "values": values,
        "per_second": len(delays) / seconds,
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
    }


def compare_with(values: dict[int, tuple[float, ...]], truth: dict[int, tuple[float, ...]]) -> dict:
    ids = sorted(values)
    return compare(np.array([values[i] for i in ids]), np.array([truth[i] for i in ids]))
