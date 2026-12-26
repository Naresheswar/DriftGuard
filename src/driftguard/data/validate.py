"""Data checks. Errors stop the pipeline; warnings are for a person to judge."""

import polars as pl

REQUIRED = [
    "transaction_id", "customer_id", "card_id", "event_time", "amount",
    "merchant_id", "mcc", "channel", "is_fraud",
]  # fmt: skip


def validate(cleaned: pl.LazyFrame) -> dict:
    """Check every row of the full file, not only the chosen date range."""
    stats = cleaned.select(
        pl.len().alias("rows"),
        *[pl.col(c).is_null().sum().alias(f"null_{c}") for c in REQUIRED],
        pl.col("amount").is_finite().not_().sum().alias("non_finite_amounts"),
        (pl.col("amount") <= 0).sum().alias("zero_or_negative_amounts"),
        pl.col("is_fraud").sum().alias("frauds"),
        pl.col("event_time").min().alias("first_event"),
        pl.col("event_time").max().alias("last_event"),
        pl.col("customer_id").n_unique().alias("customers"),
        pl.col("card_id").n_unique().alias("cards"),
    ).collect(engine="streaming")
    s = stats.row(0, named=True)

    errors, warnings = [], []
    if s["rows"] == 0:
        errors.append("The file has no rows")
    for column in REQUIRED:
        if s[f"null_{column}"]:
            errors.append(f"{s[f'null_{column}']:,} rows have a missing or unreadable {column}")
    if s["non_finite_amounts"]:
        errors.append(f"{s['non_finite_amounts']:,} amounts are infinite or not a number")
    if s["rows"] and not s["frauds"]:
        errors.append("No fraud rows were found")
    if s["zero_or_negative_amounts"]:
        warnings.append(f"{s['zero_or_negative_amounts']:,} amounts are zero or negative")
    return {"errors": errors, "warnings": warnings, "stats": s}


def count_repeats(transactions: pl.LazyFrame) -> int:
    """Rows identical to another in everything but ID. Reported, never silently removed."""
    columns = [c for c in transactions.collect_schema().names() if c != "transaction_id"]
    counts = transactions.group_by(columns).len()
    return counts.select((pl.col("len") - 1).sum()).collect(engine="streaming").item() or 0


def fraud_by_period(cleaned: pl.LazyFrame, every: str) -> pl.DataFrame:
    """Transactions, frauds and fraud rate for each year ('1y') or month ('1mo')."""
    return (
        cleaned.group_by(pl.col("event_time").dt.truncate(every).alias("period"))
        .agg(pl.len().alias("transactions"), pl.col("is_fraud").sum().alias("frauds"))
        .with_columns((100 * pl.col("frauds") / pl.col("transactions")).alias("fraud_pct"))
        .sort("period")
        .collect(engine="streaming")
    )
