# Streaming version: Kafka, Flink and Feast (Phase 7)

This is a second way to run live scoring. The HTTP service from version 1 still works and is still the
faster one. All payments are synthetic and replayed.

```mermaid
flowchart LR
  replay[Payments, in order] --> p[(Kafka<br/>payments)]
  p --> flink[Flink<br/>one history per customer]
  flink --> f[(Kafka<br/>payment-features)]
  flink -- unusable --> r[(refused-payments)]
  f --> worker[Scoring worker<br/>live and silent model]
  worker --> pg[(PostgreSQL)]
  worker --> d[(Kafka<br/>decisions)]
  f --> writer[Feast writer] --> redis[(Redis<br/>online store)]
  redis --> feast[Feast server]
  files[Dated history files] --> feast
```

## What each tool does

| Tool | In one sentence | Its job here |
|---|---|---|
| **Kafka** | A log that many programs can read at their own speed | Keeps every payment, so work can be repeated after a crash |
| **Flink** | Keeps memory per key while a stream runs, and saves it regularly | Holds each customer's history and calculates the 13 features |
| **Feast** | One definition of a feature for training and for live use | Looks up a history as it was at any past moment, and as it is now |

All of them call the same `compute` function as version 1. Nothing was rewritten.

## Design choices

| Choice | Rejected | Why |
|---|---|---|
| Flink calculates the features **for each payment** | Flink's sliding windows | Windows give one result per period. A decision needs the hour before *this* payment |
| Score what Flink sends | Ask Feast when a payment arrives | Feast can be a moment behind (measured below) |
| "At least once" delivery, and recognise repeats | Kafka "exactly once" | Exactly once holds results until the next checkpoint, up to 10 s here |
| Kafka key = customer | Random partitions | One customer's payments must stay in order |
| Unusable messages go to their own topic | Raise an error | An error would restart Flink on the same message forever |
| Separate images for Flink and Feast | One environment | They need older pandas versions than the fraud model |
| Explain only flagged payments | Explain all, as the HTTP service does | Explaining takes over 100 times as long as scoring |

## Results

### Speed

One laptop, 60 seconds per rate, two rounds. Time runs from when a payment was due until its decision was
read back from Kafka.

| Payments per second | Round 1, median / 95th / 99th | Round 2 |
|---|---|---|
| 50 | 89 / 149 / 172 ms | 88 / 147 / 169 ms |
| 100 | 94 / 161 / 190 ms | 91 / 155 / 181 ms |
| 200 | 96 / 163 / 197 ms | 98 / 169 / 206 ms |
| 500 | 192 / 286 / 332 ms | 196 / 281 / 314 ms |
| As fast as possible | 1,537 per second (100,000 payments, one worker) | |

**This is slower than the HTTP service** (95th percentile 12 to 18 ms at 100 per second in its good runs), and it misses
the project's goal of 100 ms. Each payment passes through Kafka three times. In return, it did not lose
work when programs were killed, and it handled 500 per second.

Two changes brought the delay down. Running Python inside Flink's Java process cut a single payment's trip
through Flink from 30 to 12 ms. Explaining only flagged payments stopped the scoring worker from falling
behind.

### Crashes

Payments kept arriving at 200 per second while a program was killed without warning.

| Killed | Sent | Decided | Decisions repeated | Longest delay |
|---|---|---|---|---|
| Flink's TaskManager, once | 12,000 | 12,000 | 787 | 26 s |
| Scoring worker, 12 times | 60,000 | 60,000 | 21 | 12 s |

The test script restarted each program straight away.

**The first version failed this test.** Killing the worker lost 5 decisions. It told Kafka "done" without
naming the messages, and Kafka then also marked the next, unfinished batch. That happened in 10 of 15
tries in a small experiment, and in none after naming the exact messages.

### The features are right

| Check | Payments | Different features |
|---|---|---|
| Flink against an offline recalculation | 289,000 | 0 |
| Feast training lookup against the training features | 20,000 | 0 |
| The same lookup with plain payment times | 20,000 | **20,000** |

**Why plain times fail.** Feast looks for the newest history "at or before" the payment. The data has
whole minutes only, so each payment finds the history that already includes itself. `is_new_merchant`
can then never be true. Here every history is dated a few microseconds after its own payment, and each
payment looks just before that. The first check that comes to mind, "does it run?", would not have shown this.

**Rounding.** About 5% of the rows differ in `amount_z` after about 13 digits, because Windows and Linux
round `log1p` differently. Scores were identical. The check allows a difference of 0.000000001 and
reports these rows separately.

### Feast can be behind

A service that asks Feast, answers, and then publishes the payment (3,000 payments per rate):

| Payments per second | Outdated features | Lookup, median / 95th |
|---|---|---|
| 10 | 0 | 53 / 60 ms |
| 50 | 20 (0.7%) | 53 / 69 ms |
| 100 | 52 (1.7%) | 54 / 92 ms |

The customer paid again before the first payment had passed through Kafka and Flink. These numbers are
**higher than in real life**: the replay squeezes days into minutes, so one customer's payments come
much closer together. The risk is still real where it matters, because fraud can come as several quick payments.

## Is it worth it?

For this project alone, **no**. One service with PostgreSQL and Redis is simpler and answers faster. The streaming
version makes sense when several teams need the same payments or features, when no payment may be lost
while a service is down, or when histories are too large for one machine.

## Run it

Needs about 5 GB of free memory for WSL, and the model from version 1. Each of steps 1, 3 and 5 keeps its
own terminal.

1. Main databases: `wsl docker compose -f compose.yaml -f compose.hostnet.yaml up`
2. Once: `driftguard feast-export` (about 2 minutes)
3. `wsl docker compose -f compose.streaming.yaml -f compose.streaming.hostnet.yaml up --build`
4. `driftguard --config configs/streaming.yaml stream-setup`
5. `driftguard --config configs/streaming.yaml stream-score`
6. `driftguard --config configs/streaming.yaml stream --limit 5000 --rate 100`
7. `driftguard --config configs/streaming.yaml check-live`

Flink's own page is at http://127.0.0.1:8081. More checks:

- `driftguard --config configs/streaming.yaml feast-online` compares Feast's live answers with Flink's.
- `wsl docker compose -f compose.streaming.yaml -f compose.streaming.hostnet.yaml exec feast python -m driftguard.feature_store.check_history`
  checks the training lookup.

To start again, run step 3 with `down -v` instead of `up --build`, then step 3 and
`stream-setup --reset`. This deletes only streaming data.

## Limits

- `compose.streaming.yaml` alone (without the `hostnet` file) has only been checked for mistakes in the
  file. It cannot run on the machine this was built on.
- One Kafka broker and one Flink JobManager. If the JobManager stops, submit the job again: it rebuilds
  everything from Kafka. The Kubernetes setup runs the API version only, not this one.
- Drift checks, retraining and promotion were not run on the streaming database. The scoring worker
  uses the same model switching code, but a rollback there was not measured.
- Feast is not used to train the model. Its lookup pairs each payment with the customer's whole history, and
  20,000 payments at once used more than 5 GB. It is checked on batches of 1,000 instead.
- After a restart of Redis, Feast's online store is empty. Run step 3 with `down -v` and start again.
- The Feast and Flink containers are not covered by automated tests. The functions they call are.
