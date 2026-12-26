"""Time-based splits and the rule for when a label may be used."""

from datetime import datetime

import polars as pl

from driftguard.config import SplitDates

PERIODS = ("warmup", "train", "valid", "stream")


def period(transactions: pl.DataFrame, split: SplitDates, name: str) -> pl.DataFrame:
    """Rows of one period. The start is included and the end is not, so none overlap."""
    edges = [
        split.warmup_start, split.train_start, split.valid_start,
        split.stream_start, split.stream_end,
    ]  # fmt: skip
    i = PERIODS.index(name)
    return transactions.filter(
        pl.col("event_time").is_between(edges[i], edges[i + 1], closed="left")
    )


def with_known_labels(
    transactions: pl.DataFrame, labels: pl.DataFrame, as_of: datetime
) -> pl.DataFrame:
    """Attach labels, keeping only rows whose label had arrived by `as_of`.

    All fitting and threshold selection must go through here. Recent rows drop out
    because their true result was not known yet.
    """
    known = labels.filter(pl.col("available_at") <= as_of)
    return transactions.join(
        known.select("transaction_id", "is_fraud"),
        on="transaction_id",
        how="inner",
        maintain_order="left",
        validate="1:1",
    )
