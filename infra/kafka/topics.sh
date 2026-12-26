#!/bin/bash
# Four partitions: one customer always uses the same one, so their payments stay in order.
# Kept forever: after losing everything else, Flink rebuilds every history from `payments`.
# Kafka's own clock stamps every message, because Windows and WSL clocks can differ.
set -euo pipefail
for topic in payments payment-features refused-payments decisions; do
  /opt/kafka/bin/kafka-topics.sh --bootstrap-server "$KAFKA" --create --if-not-exists \
    --topic "$topic" --partitions 4 --replication-factor 1 \
    --config retention.ms=-1 --config message.timestamp.type=LogAppendTime
done
