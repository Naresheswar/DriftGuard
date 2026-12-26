#!/bin/bash
# Two copies of the job would do the work twice, so look before submitting.
set -euo pipefail
if flink list --running --jobmanager "$JOBMANAGER" | grep -q driftguard-features; then
  echo "The job is already running"
  exit 0
fi
# thread: run Python inside the Java process. The default, a separate process, made payments queue.
# bundle.*: hand payments to Python after 5 ms instead of the default 1 s.
exec flink run --detached --jobmanager "$JOBMANAGER" \
  -Dparallelism.default=4 \
  -Dpython.execution-mode=thread \
  -Dpython.fn-execution.bundle.time=5 \
  -Dpython.fn-execution.bundle.size=1000 \
  -Dexecution.buffer-timeout.interval=5ms \
  -Dexecution.checkpointing.interval=10s \
  -Dexecution.checkpointing.storage=filesystem \
  -Dexecution.checkpointing.dir=file:///checkpoints \
  -Drestart-strategy.type=fixed-delay \
  -Drestart-strategy.fixed-delay.attempts=100 \
  -Drestart-strategy.fixed-delay.delay=2s \
  --python /app/src/driftguard/streaming/flink_job.py
