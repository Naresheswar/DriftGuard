"""The simplest sensible detector: how large is this purchase for this customer?"""

import polars as pl

from driftguard.data.load import ORDER


def amount_ratio(transactions: pl.DataFrame, min_history: int) -> pl.DataFrame:
    """Score = amount / the customer's average EARLIER purchase.

    `shift(1)` removes the current row from its own average. Refunds score 0 and do not
    count towards the average. Customers with little history get 1.0, meaning "normal".
    """
    purchase = pl.col("amount") > 0
    paid = pl.when(purchase).then(pl.col("amount")).otherwise(0.0)
    ordered = transactions.sort(ORDER).with_columns(
        paid.cum_sum().shift(1).over("customer_id").alias("_past_sum"),
        purchase.cast(pl.Int64).cum_sum().shift(1).over("customer_id").alias("_past_count"),
    )
    return ordered.select(
        "transaction_id",
        pl.when(~purchase)
        .then(0.0)
        .when(pl.col("_past_count").fill_null(0) < min_history)
        .then(1.0)
        .otherwise(pl.col("amount") * pl.col("_past_count") / pl.col("_past_sum"))
        .alias("score"),
    )
