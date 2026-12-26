#!/bin/bash
set -euo pipefail
# Large reads through a Windows folder sometimes fail in WSL ("Cannot allocate memory").
mkdir -p /state/history
cp /history/*.parquet /state/history/
cd /repo
feast apply
# Fill the online store with each customer's history as it stood when the stream begins.
# Feast skips rows older than what Redis already has, so repeating this is safe.
python -m driftguard.feature_store.load_online
# By default a process restarts after 1,000 requests, and lookups then hung for up to 30 s.
exec feast serve --host "$FEAST_HOST" --port 6566 --no-access-log --workers 2 --max-requests 0
