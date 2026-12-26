"""Keep Feast's online store up to date from Kafka. Runs in Feast's image.

It reads the same messages as the scoring worker, in its own group, so neither waits for
the other.
"""

import json
import os

import pandas as pd
from confluent_kafka import Consumer
from feast import FeatureStore

from driftguard.feature_store.writer_rows import tables
from driftguard.streaming.events import FEATURES_TOPIC
from driftguard.streaming.kafka import SEND_AT_ONCE, arrived, finished


def main() -> None:
    store = FeatureStore("/repo")
    consumer = Consumer(
        {
            "bootstrap.servers": os.environ["KAFKA"],
            "group.id": "feast-writer",
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
            "fetch.wait.max.ms": 10,
            **SEND_AT_ONCE,
        }
    )
    consumer.subscribe([FEATURES_TOPIC])
    print("Writing histories to the online store")
    while True:
        batch = arrived(consumer, 1000, wait=1)
        if not batch:
            continue
        for name, rows in tables([json.loads(m.value()) for m in batch]).items():
            if rows:
                frame = pd.DataFrame(rows)
                frame["recorded_at"] = pd.to_datetime(frame["recorded_at"], utc=True)
                store.write_to_online_store(name, frame)
        # After writing. Repeats after a crash are harmless: Feast ignores older rows.
        consumer.commit(offsets=finished(batch), asynchronous=False)


if __name__ == "__main__":
    main()
