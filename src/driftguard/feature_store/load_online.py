"""Copy the newest history of every customer into the online store. Runs in Feast's image.

`feast materialize` does the same, but this version reads all 5 million rows into memory first
(12 s and 3.7 GB, against 1 s here). DuckDB finds the newest rows and Feast only writes those.
"""

import time

import duckdb
from feast import FeatureStore

KEYS = {
    "customer_history": "customer_id",
    "customer_merchant": "customer_id, merchant_id",
    "customer_place": "customer_id, place",
}
CHUNK = 20_000


def main() -> None:
    store = FeatureStore("/repo")
    for name, keys in KEYS.items():
        started = time.perf_counter()
        newest = duckdb.sql(f"""
            SELECT * FROM '/state/history/{name}.parquet'
            QUALIFY row_number() OVER (PARTITION BY {keys} ORDER BY recorded_at DESC) = 1
        """).df()
        newest["recorded_at"] = newest["recorded_at"].dt.tz_localize("UTC")
        for start in range(0, len(newest), CHUNK):
            store.write_to_online_store(name, newest.iloc[start : start + CHUNK])
        seconds = time.perf_counter() - started
        print(f"{name}: {len(newest):,} rows online ({seconds:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
