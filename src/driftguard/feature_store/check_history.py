"""Compare Feast's training lookup with the features the model was trained on.

Runs in Feast's image:  python -m driftguard.feature_store.check_history
It asks twice: with the exact lookup times, and as if every time were only a whole minute.
"""

import json
import time

import pandas as pd
from feast import FeatureStore

from driftguard.features.compare import compare
from driftguard.features.core import FEATURES

CHUNK = 1000  # Feast pairs each payment with the customer's whole history, which needs memory
ASK = [f"payment_features:{name}" for name in FEATURES]


def look_up(store: FeatureStore, requests: pd.DataFrame, moment: str) -> pd.DataFrame:
    entities = requests.drop(columns=["event_time", "looked_up_at", "whole_minute"]).assign(
        event_timestamp=pd.to_datetime(requests[moment], utc=True)
    )
    found = store.get_historical_features(entity_df=entities, features=ASK).to_df()
    return found.set_index("transaction_id").loc[requests["transaction_id"], list(FEATURES)]


def main() -> None:
    store = FeatureStore("/repo")
    requests = pd.read_parquet("/state/history/requests.parquet")
    expected = pd.read_parquet("/state/history/expected.parquet")
    assert requests["transaction_id"].equals(expected["transaction_id"])
    # With plain times, "at or before" includes the payment itself and any other in its minute.
    # Asking one millisecond later finds exactly those rows.
    requests["whole_minute"] = requests["event_time"] + pd.Timedelta(milliseconds=1)
    for name, moment in (("exact", "looked_up_at"), ("whole_minute", "whole_minute")):
        started = time.perf_counter()
        parts = [requests.iloc[i : i + CHUNK] for i in range(0, len(requests), CHUNK)]
        found = pd.concat([look_up(store, part, moment) for part in parts])
        result = compare(found.to_numpy(float), expected[list(FEATURES)].to_numpy(float)) | {
            "seconds": time.perf_counter() - started
        }
        found.reset_index().to_parquet(f"/state/{name}.parquet")
        print(json.dumps({name: result}), flush=True)


if __name__ == "__main__":
    main()
