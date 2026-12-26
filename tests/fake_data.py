"""Generated rows in the raw TabFormer layout. For testing code only, never for results."""

import numpy as np
import polars as pl


def fake_raw(rows: int, customers: int, seed: int, start: str, end: str) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    minutes = int((np.datetime64(end) - np.datetime64(start)) / np.timedelta64(1, "m"))
    when = np.datetime64(start, "us") + rng.integers(minutes, size=rows) * np.timedelta64(1, "m")
    fraud = rng.random(rows) < 0.02
    amount = np.where(rng.random(rows) < 0.04, -1, 1) * rng.lognormal(3, 1, rows)
    amount = np.where(fraud, np.abs(amount) * 4, amount).round(2)
    online = rng.random(rows) < 0.2
    time = pl.Series(when)
    return pl.DataFrame(
        {
            "User": rng.integers(customers, size=rows),
            "Card": rng.integers(3, size=rows),
            "Year": time.dt.year(),
            "Month": time.dt.month(),
            "Day": time.dt.day(),
            "Time": time.dt.strftime("%H:%M"),
            "Amount": "$" + pl.Series(amount).cast(pl.String),
            "Use Chip": np.where(online, "Online Transaction", "Chip Transaction"),
            "Merchant Name": rng.integers(-(2**62), 2**62, size=500)[rng.integers(500, size=rows)],
            "Merchant City": np.where(online, "ONLINE", "Boston"),
            "Merchant State": pl.Series(np.where(online, "", "MA")).replace("", None),
            "Zip": pl.Series(np.where(online, "", "2110.0")).replace("", None),
            "MCC": rng.choice([5411, 5812, 4829], rows),
            "Errors?": pl.Series(rng.choice(["", "Bad PIN"], rows, p=[0.98, 0.02])).replace(
                "", None
            ),
            "Is Fraud?": np.where(fraud, "Yes", "No"),
        }
    )
