"""Turn the raw TabFormer CSV into clean, typed Parquet files.

Transactions and labels are written to separate files on purpose. Code that builds
features only receives transactions, so it cannot read the answer by accident.
"""

import hashlib
from datetime import timedelta
from pathlib import Path

import polars as pl

from driftguard.config import SplitDates

RAW_COLUMNS = [
    "User", "Card", "Year", "Month", "Day", "Time", "Amount", "Use Chip", "Merchant Name",
    "Merchant City", "Merchant State", "Zip", "MCC", "Errors?", "Is Fraud?",
]  # fmt: skip

ORDER = ["event_time", "transaction_id"]


def scan_raw(path: Path) -> pl.LazyFrame:
    """Describe how to read the CSV. Nothing is loaded until a result is requested."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. See 'Get the data' in README.md.")
    # Read everything as text: automatic type guessing could silently change values.
    raw = pl.scan_csv(path, infer_schema=False, row_index_name="transaction_id")
    missing = sorted(set(RAW_COLUMNS) - set(raw.collect_schema().names()))
    if missing:
        raise ValueError(f"Raw file is missing columns: {missing}")
    return raw


def clean(raw: pl.LazyFrame) -> pl.LazyFrame:
    """Rename and convert columns. Bad values become null, which validation then reports."""

    def number(name: str, dtype: type[pl.DataType]) -> pl.Expr:
        return pl.col(name).str.strip_chars().cast(dtype, strict=False)

    clock = pl.col("Time").str.strip_chars().str.split(":")
    label = pl.col("Is Fraud?").str.strip_chars()
    return raw.select(
        pl.col("transaction_id").cast(pl.Int64),
        number("User", pl.Int32).alias("customer_id"),
        pl.concat_str(
            pl.col("User").str.strip_chars(), pl.col("Card").str.strip_chars(), separator="-"
        ).alias("card_id"),
        pl.concat_str(
            pl.col("Year").str.strip_chars(),
            pl.col("Month").str.strip_chars().str.zfill(2),
            pl.col("Day").str.strip_chars().str.zfill(2),
            clock.list.get(0, null_on_oob=True).str.zfill(2),
            clock.list.get(1, null_on_oob=True).str.zfill(2),
            separator="-",
        )
        .str.to_datetime("%Y-%m-%d-%H-%M", strict=False, time_unit="us")
        .alias("event_time"),
        pl.col("Amount")
        .str.replace_all(r"[$,\s]", "")
        .cast(pl.Float64, strict=False)
        .alias("amount"),
        number("Merchant Name", pl.Int64).alias("merchant_id"),
        number("MCC", pl.Int32).alias("mcc"),
        pl.col("Merchant City").alias("city"),
        pl.col("Merchant State").alias("state"),
        pl.col("Use Chip").alias("channel"),
        pl.col("Errors?").alias("errors"),
        pl.when(label == "Yes").then(True).when(label == "No").then(False).alias("is_fraud"),
    )


def write_window(
    cleaned: pl.LazyFrame, split: SplitDates, delay: timedelta, out_dir: Path
) -> tuple[Path, Path]:
    """Write the chosen date range, in time order, with labels in their own file."""
    window = cleaned.filter(
        pl.col("event_time").is_between(split.warmup_start, split.stream_end, closed="left")
    ).sort(ORDER)
    transactions, labels = out_dir / "transactions.parquet", out_dir / "labels.parquet"
    window.drop("is_fraud").sink_parquet(transactions)
    window.select(
        "transaction_id",
        "is_fraud",
        "event_time",
        (pl.col("event_time") + delay).alias("available_at"),
    ).sink_parquet(labels)
    return transactions, labels


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
