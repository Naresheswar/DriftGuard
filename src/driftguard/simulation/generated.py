"""Generated card data, so the whole system can be tried without downloading anything.

Two fraud patterns are written in by hand: expensive online electronics at first, then
mid-priced fuel paid in a far city. Any score reached on this data is meaningless.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

START, END = datetime(2016, 1, 1), datetime(2017, 8, 1)
PATTERN_CHANGES = datetime(2017, 3, 1)
SHOPS = {5411: 40, 5812: 25, 5541: 20, 5732: 90, 4829: 60}  # category and its usual amount


def generate(path: Path, rows: int, customers: int = 150, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    minutes = int((END - START).total_seconds() // 60)
    when = np.datetime64(START, "us") + np.sort(rng.integers(minutes, size=rows)) * np.timedelta64(
        1, "m"
    )
    fraud = rng.random(rows) < 0.02
    late = when >= np.datetime64(PATTERN_CHANGES)
    early_fraud, late_fraud = fraud & ~late, fraud & late

    mcc = rng.choice(list(SHOPS), rows, p=[0.35, 0.25, 0.2, 0.1, 0.1])
    mcc = np.where(early_fraud, 5732, np.where(late_fraud, 5541, mcc))
    amount = np.array([SHOPS[m] for m in mcc]) * rng.lognormal(0, 0.5, rows)
    amount = np.where(early_fraud, amount * 3, np.where(late_fraud, amount * 4, amount))
    online = np.where(fraud, early_fraud, rng.random(rows) < 0.2)
    away = np.where(late_fraud, True, rng.random(rows) < 0.05)
    city = np.where(online, "ONLINE", np.where(away, "Miami", "Boston"))
    state = np.where(online, "", np.where(away, "FL", "MA"))
    zip_code = np.where(online, "", np.where(away, "33101.0", "2110.0"))
    time = pl.Series(when)
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "User": rng.integers(customers, size=rows),
            "Card": rng.integers(2, size=rows),
            "Year": time.dt.year(),
            "Month": time.dt.month(),
            "Day": time.dt.day(),
            "Time": time.dt.strftime("%H:%M"),
            "Amount": "$" + pl.Series(amount.round(2)).cast(pl.String),
            "Use Chip": np.where(online, "Online Transaction", "Chip Transaction"),
            "Merchant Name": mcc * 1000 + rng.integers(60, size=rows),
            "Merchant City": city,
            "Merchant State": pl.Series(state).replace("", None),
            "Zip": pl.Series(zip_code).replace("", None),
            "MCC": mcc,
            "Errors?": pl.Series([None] * rows, dtype=pl.String),
            "Is Fraud?": np.where(fraud, "Yes", "No"),
        }
    ).write_csv(path)
