# DriftGuard

[![CI](https://github.com/Naresheswar/DriftGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/Naresheswar/DriftGuard/actions/workflows/ci.yml)

A fraud detection system that scores transactions, notices when patterns change, and replaces
its model only when a new one is proven better.

**All nine phases are complete.** All data is synthetic, so no score here says anything about real fraud.

## What it shows

- Payments are scored live with exactly the features used in training (0 differences in 489,245 payments).
- Models are replaced only after a silent test on fixed rules, and one command brings the old one back.
- **The design was then tested on almost three years of held-back data, and lost to a simpler one.**
  Retraining every 12 weeks cost $281,804. Alerts plus promotion rules cost $315,721. Never retraining
  cost $426,476, more than having no model at all. Why this happened is in the
  [experiment report](docs/experiment_report.md).

- **A graph neural network ranked payments much better** (PR-AUC 0.914 against 0.829 on validation), but like every
  model it failed once fraud changed and it was not retrained. See the [advanced studies](docs/advanced_studies.md).

![Monthly cost of each strategy](docs/monthly_cost.png)

## Try it with one command

Needs Docker with Compose. Nothing to download: it uses **generated** data, so its scores mean nothing.

```
docker compose -f compose.demo.yaml up --build
```

It generates data, trains the models, starts the service and replays seven months in about 5 minutes
(plus about 8 minutes to build the image the first time). Fraud changes on 1 March 2017. Watch the alert, the
rejected model and the promoted model at http://127.0.0.1:3000, and try the API at
http://127.0.0.1:8000/docs. The [demo script](docs/demo_script.md) takes two minutes.

If it says "failed to create network", your WSL kernel lacks bridge networking. Use
`compose.demo.hostnet.yaml` instead. The full demo was tested with that file, because the machine this was
built on cannot run the first one. GitHub's checks start the first one and confirm that the service answers. To remove everything, run the same command with `down -v`.

## How it works

```mermaid
flowchart LR
  stream[Later transactions,<br/>replayed in order] --> api[FastAPI service<br/>4 processes]
  api <--> redis[(Redis<br/>recent customer history)]
  api <--> pg[(PostgreSQL<br/>payments, scores, labels,<br/>model history)]
  api -. after answering .-> silent[Silent challenger]
  silent --> pg
  labels[True results,<br/>7 days late] --> checks
  pg --> checks[Prefect checks<br/>drift and performance]
  checks -- alert --> train[Retrain]
  train --> mlflow[(MLflow<br/>model versions)]
  train -- starts --> silent
  checks -- enough evidence --> rules{All six<br/>rules pass?}
  rules -- yes --> live[Promote]
  rules -- no --> reject[Reject]
  live --> pg
  pg -- polled every second --> api
  api --> prom[Prometheus] --> grafana[Grafana]
  pg --> grafana
```

| Document | Contents |
|---|---|
| [Experiment report](docs/experiment_report.md) | Four strategies, four kinds of change, five seeds |
| [Model card](docs/model_card.md) | Intended use, results and limits |
| [Streaming version](docs/streaming.md) | Kafka, Flink and Feast: design, crash tests, and whether they are worth it |
| [Advanced studies](docs/advanced_studies.md) | Graph network, review order, blocked payments, evasion, ONNX, Kubernetes |
| [Demo script](docs/demo_script.md) | Two minutes, minute by minute |

## Set up (Windows, Python 3.12)

```powershell
py -V:Astral/CPython3.12.16 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest
```

## Get the data

Download the [IBM TabFormer card dataset](https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions)
(synthetic, Apache 2.0) and place `credit_card_transactions-ibm_v2.csv` in `data/raw/`.
Data files are ignored by git.

## Run it

| Command | What it does |
|---|---|
| `driftguard setup` | Does every step below that is not finished yet, then registers and seeds |
| `driftguard prepare` | Checks the CSV; writes transactions and labels as separate Parquet files |
| `driftguard profile` | Shows fraud by year and by split |
| `driftguard audit` | Finds columns, or pairs of columns, that give the answer away |
| `driftguard baseline` | Scores two simple rules on the validation period |
| `driftguard features` | Builds features by replaying history through the live feature code |
| `driftguard train` | Tunes, trains, calibrates and compares the models (about 20 minutes) |

Run them as `.venv\Scripts\driftguard.exe <command>`. Reports go to `reports/`.
To browse the runs: `.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db`

## Run the live service

Needs Docker. The service loads the MLflow model `driftguard-fraud` with the alias `champion`.
`driftguard train` does not set that alias; register the chosen run in the MLflow UI first.
The alias is read only on the first start. After that the `deployments` table decides which model is
live, and the alias follows it.

1. Start the databases and dashboards, and leave the window open:
   `docker compose up` (Docker inside WSL: `wsl docker compose up`).
   If it says "failed to create network", the WSL kernel lacks bridge networking. Use
   `wsl docker compose -f compose.yaml -f compose.hostnet.yaml up` instead.
2. `driftguard seed` stores customer histories up to the start of the stream (`--reset` restarts).
3. `driftguard serve` starts the API. Try it at http://127.0.0.1:8000/docs
4. `driftguard replay --limit 5000 --rate 100` sends the next transactions. Use
   `--days 7` for whole simulated days. It always continues where the last replay stopped.
5. `driftguard check-live` recalculates everything offline and compares.

Tests that need the databases are skipped when they are not running. Set
`DRIFTGUARD_REQUIRE_SERVICES=1` to make that a failure instead.

### Review payments

Open http://127.0.0.1:8000/review while the service runs. It shows one recent payment at a time with its risk
and main reasons. Answer with the buttons or the keys F (fraud), H (honest) and U (undo). Answers count
as labels at once and are used in the next retraining. The true result replaces them when it arrives.

### Kubernetes

Build the image first: `docker compose -f compose.demo.yaml build` (or the `hostnet` file).

- A normal cluster that can find the image, with an ingress and a metrics server (not tested):
  `kubectl apply -k infra/k8s`
- WSL without bridge networking (tested): `wsl bash infra/k8s/local/up.sh`, then
  `wsl bash infra/k8s/local/loadtest.sh` to watch it add copies. See everything with
  `wsl docker exec driftguard-k8s kubectl get all -n driftguard`. Stop it with `wsl docker stop driftguard-k8s`.

It uses generated data. Its web pages cannot be opened from Windows, because this small cluster has no outside
network.

### Monitoring

1. `driftguard reference` saves the champion's normal behaviour (July to December 2016). Run it once
   for each new model version.
2. `driftguard monitor` releases labels that are due, then checks drift and performance. Periods
   already reported are skipped. To repeat it, run `driftguard prefect` in one terminal and
   `driftguard monitor --every 60` in another. Past runs are at http://127.0.0.1:4200
3. Open http://127.0.0.1:3000 for the dashboards (no login needed to view).
4. `driftguard drill` tests the checks with simulated changes.

| Check | How often | Needs labels | Limits (`configs/base.yaml`) |
|---|---|---|---|
| PSI for every input and the score | each simulated week | no | warning 0.1, alert 0.25 |
| PR-AUC, recall, cost | each 4 weeks, once labels arrive | yes | PR-AUC down 10% / 25% from validation |

A period with fewer than 30 frauds is reported as "not enough evidence". No check can change the
live model. An alert can only start the process below; a warning cannot.

Drift and performance are stored in PostgreSQL because they belong to simulated 2017 dates, while
Prometheus stamps everything with the real time. Prometheus holds service health only. It runs in
WSL and cannot reach the API on Windows, so the API sends its metrics through a Pushgateway.

### Replacing the model

```
alert, or `driftguard retrain`
   -> train on the last 18 months of known labels
   -> score silently beside the live model (answers are saved, never used)
   -> judge once, on the first 14 to 56 days that contain 50 frauds
   -> promote or reject
```

| Command | What it does |
|---|---|
| `driftguard retrain` | Trains a new model now and starts its silent test |
| `driftguard monitor` | Also judges the test when it is due, or retrains after an alert |
| `driftguard models` | Shows the live model and every change with its reasons |
| `driftguard rollback` | Returns to the previous model without a restart |
| `driftguard lifecycle-drill` | Tests the promotion rules with simulated changes |
| `driftguard experiment` | Compares the strategies on the whole stream (about 2 hours) |
| `driftguard loadtest` | Measures response times at fixed request rates |

Every rule must pass:

| Rule | Limit |
|---|---|
| Cheaper | at least 5% lower cost than the live model on the same transactions |
| Not luck | 95% interval of the cost change is entirely below $0 (resampling customers) |
| Ranking | PR-AUC no more than 0.02 lower |
| Calibration | predicts 0.5 to 2 times the actual fraud |
| Speed | 95th percentile at most 20 ms for the model alone |
| Coverage | scored at least 99% of the transactions |

With fewer than 50 frauds in 56 days the new model is rejected. After an automatic or manual
training, alerts cannot start another for 28 days. A rollback works once, so running it twice cannot
bring the bad model back.

### Safety rules

- A transaction is scored once. Repeating it returns the saved answer; reusing its ID with
  different details returns 409. A transaction older than the customer's last one also returns 409.
- PostgreSQL holds the truth. Redis is a copy that is deleted before each save, so a crash leaves
  it missing (then rebuilt) and never out of date.

### Phase 3 measurements

First 83,500 stream transactions, on one laptop with the client and service on Windows and the
databases in WSL. This is an early check, not the Phase 6 load test.

| Check | Result |
|---|---|
| Rows where live and offline features differ | 0 |
| Largest score difference | 0 |
| Response time at 100 requests/s, two 60 s runs (median / 95th / 99th) | 20-22 / 59-60 / 75-79 ms |
| Highest rate reached with 8 workers | about 160 requests/s |

### Phase 4 results

**Simulated changes** (`driftguard drill`, April to June 2016, 13 weeks):

| Simulated change | Weeks with a PSI warning | PR-AUC in each 4-week period | Performance status |
|---|---|---|---|
| None | 0 of 13 | 0.82, 0.83, 0.79 | ok |
| Prices rise 50% (harmless) | 13 of 13 | 0.81, 0.81, 0.76 | ok |
| Fraud moves in person (harmful) | 0 of 13 | 0.09, 0.13, 0.09 | alert |

PSI warned about the harmless change and missed the harmful one. The threshold and calibration were
set on this same period, so "None" is slightly flattering.

**Real stream**, 1 January to 7 February 2017 (178,488 transactions): no PSI warning in 5 weeks.
The first 4-week period had 0 frauds and 552 false alarms, costing $2,760.

### Phase 5 results

**Simulated changes** (`driftguard lifecycle-drill`). The change starts on 1 July 2016, new models are
trained on 1 September and judged on 14 days with 134 frauds. "Afterwards" is the rest of 2016 (899
frauds), which the rules never saw. It shows whether the decision was right.

| Simulated case | Decision | Cost in the test, old to new | Cost afterwards, old to new | PR-AUC afterwards |
|---|---|---|---|---|
| No change | promoted | $3,048 to $2,527 | $17,424 to $15,007 | 0.828 to 0.847 |
| Labels shuffled (broken training) | rejected | $3,048 to $18,467 | $17,424 to $133,084 | 0.828 to 0.002 |
| Prices rise 50% (harmless) | promoted | $4,957 to $3,920 | $27,083 to $19,703 | 0.807 to 0.841 |
| Fraud moves in person (harmful) | promoted | $16,992 to $10,217 | $118,468 to $70,180 | 0.069 to 0.223 |

- **The rules do not meet the goal of "no promotion after a harmless change".** Newer training data
  helped even when nothing had changed, so the new model was promoted. In the full process neither
  case would retrain on its own, because the Phase 4 drill found no alerts for them (0 of 13 weeks).
- After the harmful change the new model is better but still poor: PR-AUC 0.22.
- An earlier version set the alert threshold from 100 frauds. It was promoted in the "no change" case
  and then cost more ($17,424 to $20,417). The threshold then used 400 frauds. Since
  Phase 6 it uses up to 400 and refuses to train below 100, so that months with little fraud do not block
  retraining. The promotion
  rules were not changed. This was found on 2016 data; the stream was not used.

**Real stream:** a model trained at 8 February 2017 scored silently for nine and a half weeks. It
raised 420 alerts where the live model raised 1,348, all of them false. It was still **rejected**
on 15 April, because 56 days contained no fraud and nothing showed that it could still catch any.
Both models scored all 310,757 transactions. Weekly 95th percentile response times during the test
were 41 to 96 ms with 8 workers sending as fast as possible; other work ran on the laptop at times.

**Rollback:** the running service returned to the old model 0.8 s after the command connected (6 s
with program start-up). All 9,217 transactions sent around the change were scored once.
Repeated in Phase 6 with four processes in the demo container, at 100 requests/s: all four changed 0.1 s
after the command connected (3.1 s for the whole command), and all 3,000 payments were scored once.

### Load test

One laptop: client and service on Windows, databases in WSL, 32 connections, 60 seconds per rate.
Times count from when each request was due, so a slow answer also delays the ones waiting behind it.
The goal was a 95th percentile under 100 ms at 100 requests/s.

| At 100 requests/s | Service alone, median / 95th / 99th | While testing a silent model |
|---|---|---|
| **One process** | 9 / 24 / 146 ms | **failed: only 63 requests/s answered** |
| **Four processes**, run 1 | 26 / 5,836 / 13,453 ms | 19 / 3,337 / 4,655 ms |
| run 2 | 25 / 6,362 / 13,852 ms | 19 / 49 / 79 ms |
| run 3 | 10 / 15 / 22 ms | 9 / 13 / 21 ms |
| run 4 | 10 / 18 / 28 ms | 9 / 12 / 20 ms |

- One process could not test a silent model at this rate. Python runs one thread at a time, and the
  second model doubles the work. Four processes fixed it.
- **The goal is met in 5 of these 8 measurements, not all.** In runs 1 and 2, some requests stalled for up to 14
  seconds. No slow database query, restarted process or service log error was found in run 2, and it did not come back
  in runs 3 and 4 with the same code. The cause is unknown.
- In runs 3 and 4 the service also handled 200 requests/s, with a 95th percentile of 13 to 17 ms.

All rates are in `reports/load_test.json`.

## Phase 1 results

Validation period: July to December 2016, 862,057 transactions, 1,613 frauds. Thresholds were
chosen on training data.

| Rule | PR-AUC (95% interval) | Recall at 1% FPR | Total cost |
|---|---|---|---|
| No skill / never alert | 0.0019 | - | $227,992 |
| Amount only | 0.0097 (0.0082-0.0111) | 12.7% | $171,275 |
| Amount against customer's usual | 0.0121 (0.0104-0.0139) | 16.6% | $162,067 |

Costs assume $5 per false alarm and the transaction amount per missed fraud.

## Phase 2 results

Same validation period. "Hard rows" leaves out payments at merchants whose past already gave the
fraud away (825 payments, 816 of them fraud).

| Model | PR-AUC (95% interval) | PR-AUC, hard rows | Recall at 1% FPR | Total cost |
|---|---|---|---|---|
| Rule | 0.012 (0.010-0.014) | 0.006 | 16.6% | $163,351 |
| Logistic regression | 0.208 (0.188-0.234) | 0.141 | 61.5% | $102,730 |
| XGBoost | 0.313 (0.287-0.342) | 0.242 | 72.7% | $96,247 |
| Logistic regression + category | 0.456 (0.426-0.487) | 0.231 | 89.8% | $48,936 |
| *Merchant lookup (shortcut)* | 0.743 (0.722-0.762) | 0.422 | 81.0% | $50,555 |
| **XGBoost + category** | **0.830 (0.811-0.844)** | **0.658** | **94.5%** | **$33,546** |

The rule's cost differs slightly from Phase 1 because its threshold now comes from the separate
calibration period.

## Rules that prevent leakage

- Splits are by time. The `stream` period is held back for the live replay.
- A label can be used only after its delay (7 days by default) has passed.
- Customer history uses earlier rows only. Tied times are ordered by position in the source file.
- Training and live scoring call the same feature functions. A test replays events one at a time,
  saving state as JSON between them, and requires identical values.
- Card errors such as "Bad PIN" are not used, since they may not be known when scoring happens.
- Tests check each rule.

## Known limits

- The data is synthetic, so scores do not show performance on real fraud.
- **Simulator shortcut:** merchant plus channel alone reaches a PR-AUC of 0.75 on validation, so
  a high model score is not evidence of skill unless it clearly beats that. The shortcut also
  reaches merchant category: in some categories every online payment in training was fraud.
- Continuous integration skips the three graph network tests, because it does not install PyTorch. They pass on
  Windows.
- The API has no login and listens on this computer only. The database password is a local default.
- Fraud is absent in some long periods, including January to October 2017. PR-AUC cannot be
  calculated there.
- Total fraud counts from the stream period were used to choose the split dates.
- The false-alarm cost of $5 is an assumption.
- Rejected models are not tested again later, and labels are assumed to be complete and correct.
