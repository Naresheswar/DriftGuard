"""Look for raw columns, alone or in pairs, that almost give the answer away.

Simulated data can contain shortcuts, such as a city that is nearly always fraud. A strong
model score would then say more about the simulator than about the model.
"""

from itertools import combinations

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

SMOOTHING = 100  # pulls rare values towards the average fraud rate


def lookup_scores(past: pl.DataFrame, later: pl.DataFrame, columns: list[str]) -> np.ndarray:
    """Score `later` with nothing but the past fraud rate of each value in `columns`."""
    base = past["is_fraud"].mean()
    rates = past.group_by(columns).agg(
        ((pl.col("is_fraud").sum() + SMOOTHING * base) / (pl.len() + SMOOTHING)).alias("rate")
    )
    scored = later.join(rates, on=columns, how="left", nulls_equal=True, maintain_order="left")
    return scored["rate"].fill_null(base).to_numpy()


def shortcut_rows(
    past: pl.DataFrame, later: pl.DataFrame, columns: list[str], min_rows: int = 20
) -> np.ndarray:
    """True where `columns` alone gave fraud away: seen often before, and mostly fraud.

    Uses the plain fraud rate. The smoothed one hides values with few rows.
    """
    giveaways = (
        past.group_by(columns)
        .agg(pl.len().alias("n"), pl.col("is_fraud").mean().alias("rate"))
        .filter((pl.col("n") >= min_rows) & (pl.col("rate") >= 0.5))
    )
    found = later.join(giveaways, on=columns, how="left", nulls_equal=True, maintain_order="left")
    return found["rate"].is_not_null().to_numpy()


def shortcut_audit(train: pl.DataFrame, valid: pl.DataFrame) -> list[dict]:
    """Learn each value's fraud rate on train, then score valid using only that value.

    Pairs matter: neither of two columns may look suspicious until they are combined.
    """
    amount_edges = sorted({train["amount"].quantile(q / 20) for q in range(1, 20)})

    def view(df: pl.DataFrame) -> pl.DataFrame:
        return df.select(
            "is_fraud",
            "merchant_id",
            "mcc",
            "city",
            "state",
            "channel",
            "errors",
            hour=pl.col("event_time").dt.hour(),
            weekday=pl.col("event_time").dt.weekday(),
            amount_band=pl.Series(np.digitize(df["amount"], amount_edges)),
        )

    past, later = view(train), view(valid)
    results = []
    names = [c for c in past.columns if c != "is_fraud"]
    for columns in [*combinations(names, 1), *combinations(names, 2)]:
        score = lookup_scores(past, later, list(columns))
        results.append(
            {
                "columns": " + ".join(columns),
                "pr_auc": float(average_precision_score(later["is_fraud"], score)),
            }
        )
    return sorted(results, key=lambda r: -r["pr_auc"])
