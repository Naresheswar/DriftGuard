"""Artificial pattern changes. Every result that uses these must be labelled as simulated."""

from datetime import datetime

import numpy as np
import polars as pl

from driftguard.data.load import ORDER


def prices_rise(transactions: pl.DataFrame, fraud_ids: pl.Series) -> pl.DataFrame:
    """Harmless: every amount grows by half. Fraud still behaves the same way."""
    return transactions.with_columns(pl.col("amount") * 1.5)


def fraud_moves_in_person(transactions: pl.DataFrame, fraud_ids: pl.Series) -> pl.DataFrame:
    """Harmful: online fraud becomes chip fraud, in the place the customer last shopped."""
    online = pl.col("channel") == "Online Transaction"
    moved = online & pl.col("transaction_id").is_in(fraud_ids.to_list())
    place = {
        name: pl.when(~online).then(pl.col(name)).forward_fill().over("customer_id")
        for name in ("city", "state")
    }
    return transactions.sort(ORDER).with_columns(
        *[pl.when(moved).then(p).otherwise(n).alias(n) for n, p in place.items()],
        pl.when(moved).then(pl.lit("Chip Transaction")).otherwise("channel").alias("channel"),
    )


def fraud_moves_online(
    transactions: pl.DataFrame,
    fraud_ids: pl.Series,
    start: datetime | None = None,
    days: int = 0,
    seed: int = 0,
) -> pl.DataFrame:
    """Harmful: in-person fraud becomes online fraud at the same merchants.

    With `days`, the share of frauds that have moved grows steadily from 0 to all over that
    time. Otherwise every fraud moves at once.
    """
    moved = transactions["transaction_id"].is_in(fraud_ids.to_list())
    if days:
        elapsed = (transactions["event_time"] - start).dt.total_seconds().to_numpy() / 86400
        # One draw per row, so the same frauds move every time this runs.
        moved &= pl.Series(np.random.default_rng(seed).random(len(moved)) < elapsed / days)
    online = {"channel": pl.lit("Online Transaction"), "city": pl.lit("ONLINE"), "state": None}
    return transactions.with_columns(
        pl.when(moved).then(value).otherwise(pl.col(name)).alias(name)
        for name, value in online.items()
    )


CHANGES = {
    "no change": lambda transactions, fraud_ids: transactions,
    "prices rise 50% (harmless)": prices_rise,
    "fraud moves in person (harmful)": fraud_moves_in_person,
}
