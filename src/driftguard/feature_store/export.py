"""Write customer histories as dated tables, which is what a feature store joins on."""

from pathlib import Path

import polars as pl

from driftguard.data.load import ORDER
from driftguard.features.core import CustomerState, Transaction, update
from driftguard.streaming.events import describe

TABLES = ("customer_history", "customer_merchant", "customer_place")


def place_of(city: str = "city", state: str = "state") -> pl.Expr:
    """The same text as `core._location`."""
    return pl.col(city) + "|" + pl.col(state).fill_null("")


def looked_up_at() -> pl.Expr:
    """When each payment asks for its history: after every earlier payment, before itself.

    Matches the microseconds that `events.describe` adds.
    """
    position = pl.int_range(pl.len()).over("customer_id", "event_time")
    return pl.col("event_time") + pl.duration(microseconds=position)


def build_tables(transactions: pl.DataFrame) -> dict[str, pl.DataFrame]:
    ordered = transactions.sort(ORDER)
    parts, rows = [], []
    states: dict[int, CustomerState] = {}
    for row in ordered.select(Transaction._fields).iter_rows():
        tx = Transaction._make(row)
        state = states.setdefault(tx.customer_id, CustomerState())
        update(state, tx)
        rows.append({"customer_id": tx.customer_id, **describe(state, tx)})
        if len(rows) == 250_000:  # Python rows are large; the table is not
            parts.append(_history(rows))
            rows = []
    parts.append(_history(rows))

    # The first visit is known from just after that payment.
    dated = ordered.with_columns(
        recorded_at=looked_up_at() + pl.duration(microseconds=1), place=place_of()
    )
    visits = dated.filter(pl.col("channel") != "Online Transaction")
    return {
        "customer_history": pl.concat(parts),
        "customer_merchant": _first(dated, "merchant_id", "merchant_seen"),
        "customer_place": _first(visits, "place", "place_seen"),
    }


def _history(rows: list[dict]) -> pl.DataFrame:
    schema = {
        "customer_id": pl.Int64,
        "recorded_at": pl.String,
        "purchases": pl.Int64,
        "amount_sum": pl.Float64,
        "log_sum": pl.Float64,
        "log_square_sum": pl.Float64,
        "last_time": pl.Int64,
        "recent_times": pl.List(pl.Int64),
        "recent_spend": pl.List(pl.Float64),
    }
    return pl.DataFrame(rows, schema=schema).with_columns(
        pl.col("recorded_at").str.to_datetime("%Y-%m-%dT%H:%M:%S%.6f", time_unit="us")
    )


def _first(rows: pl.DataFrame, column: str, name: str) -> pl.DataFrame:
    return (
        rows.group_by("customer_id", column)
        .agg(pl.col("recorded_at").min())
        .with_columns(pl.col("customer_id").cast(pl.Int64), pl.lit(1, pl.Int64).alias(name))
        .sort("recorded_at", "customer_id")
    )


def requests(transactions: pl.DataFrame) -> pl.DataFrame:
    """What Feast must be told about each payment. `event_time` stays, to show the naive join."""
    return transactions.sort(ORDER).select(
        "transaction_id",
        pl.col("customer_id").cast(pl.Int64),
        "merchant_id",
        place_of().alias("place"),
        "event_time",
        looked_up_at().alias("looked_up_at"),
        pl.col("event_time").dt.epoch("s").alias("paid_at"),
        pl.col("amount").alias("paid_amount"),
        pl.col("mcc").cast(pl.Int64).alias("paid_mcc"),
        pl.col("channel").alias("paid_channel"),
    )


def write(tables: dict[str, pl.DataFrame], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_parquet(folder / f"{name}.parquet")
