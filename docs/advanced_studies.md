# Advanced studies (phases 8 and 9)

Everything here uses synthetic data. The studies of reviews, blocked payments and evasion also **simulate
people's behaviour**, so they show how the system reacts, not what real fraudsters or analysts do.

## Short answers

1. **Links between customers and merchants help a lot, if a network learns from them.** The graph neural
   network reached a PR-AUC of 0.914 on validation, against 0.829 for the live type of model.
2. **A better model does not replace retraining.** Trained once and left alone, every model failed when
   fraud changed, and even the best one cost more than having no model.
3. **Reviewing risky payments first found the most fraud**, not reviewing uncertain ones first. Both were far
   better than random.
4. **Never count a blocked payment as proven fraud.** Doing so almost tripled the cost. Letting some through at
   random did not pay for itself here.
5. **Small changes to a payment rarely fool the model, but a familiar merchant does.**
6. **ONNX scores one payment 20 times faster, and users would hardly notice**, because the explanation
   takes most of the time.

## 1. Graph features and a graph neural network

Every payment links a customer to a merchant. The data has no devices and does not say which frauds belong
together, so this tests links in general and **not** the detection of fraud rings.

**Graph features** describe the merchant's side: how busy it is, how many different customers it has, how
many are new, and known fraud there. **The graph neural network** gets no such summary. It looks at the
latest earlier payments of the customer and the merchant, then at what those customers did before, and learns
what matters. It uses PyTorch Geometric (`GATv2Conv`, which learns how much attention each link deserves).

All models got the same rows, tuning period, calibration and five seeds. Networks tried 15 settings and trees 25.

### Validation, July to December 2016

| Model | PR-AUC | Without shortcut payments | Recall at 1% false alarms | Cost |
|---|---|---|---|---|
| Trees (XGBoost), as used live | 0.829 (0.827 to 0.831) | 0.656 | 94.4% | $33,958 |
| Trees + merchant activity | 0.852 (0.837 to 0.865) | 0.670 | 94.0% | $39,610 |
| Trees + all graph features | 0.849 (0.843 to 0.855) | 0.656 | 93.2% | $50,179 |
| Network without links | 0.793 (0.772 to 0.807) | 0.577 | 92.7% | $42,592 |
| **Graph neural network** | 0.914 (0.908 to 0.918) | 0.779 | 96.9% | $24,042 |

Numbers are averages over five seeds, with the lowest and highest. "Shortcut payments" are those at merchants
and channels already known for fraud, which this data gives away.

| Compared with | Gain in PR-AUC | 95% interval |
|---|---|---|
| Trees as used live | +0.085 | +0.074 to +0.099 |
| Trees with all graph features | +0.065 | +0.050 to +0.077 |
| The same network without links | +0.121 | +0.109 to +0.136 |

Trees with graph features rank payments better, yet **cost more**. Their probabilities were too high (by 29%
and 50% on average), so they flagged too many payments.

### Too good to be true?

A jump this large usually means leakage, so the finished network was tested on the real data:

- On three days, every later payment and its result was scrambled. **0 of 14,166 scores changed.** For the last
  payments of each day, results not yet known were flipped too, and again nothing changed.
  (On the graphics card some moved by up to 0.000004, but so did scoring the same data twice. The
  processor is exactly repeatable, so the check runs there.)
- Then parts of its view were hidden, for one of the five networks:

| What the finished network may see | PR-AUC |
|---|---|
| Everything | 0.908 |
| Past results hidden | 0.908 |
| No links to the customer's payments | 0.809 |
| No links to the merchant's latest payments | 0.842 |
| No links to the merchant's known payments | 0.813 |

Knowing about past fraud adds almost nothing. The gain comes from the payments themselves, on both sides.

### The held-back stream, 2017 to 2019

Models trained once, in 2016, and never updated. This was done after all choices were made. (The run was
restarted once to speed up the statistics. The models did not change.)

| Model | PR-AUC, whole stream | Recall at 1% false alarms | Cost | PR-AUC 2017 | 2018 | 2019 |
|---|---|---|---|---|---|---|
| Trees (XGBoost), as used live | 0.021 (0.020 to 0.022) | 16.8% | $449,282 | 0.0017 | 0.0438 | 0.0102 |
| Trees + merchant activity | 0.012 (0.011 to 0.013) | 3.2% | $685,331 | 0.0005 | 0.0268 | 0.0023 |
| Trees + all graph features | 0.011 (0.010 to 0.012) | 4.4% | $526,390 | 0.0005 | 0.0254 | 0.0026 |
| Network without links | 0.022 (0.019 to 0.025) | 18.3% | $472,680 | 0.0022 | 0.0453 | 0.0108 |
| **Graph neural network** | 0.033 (0.029 to 0.038) | 14.7% | $416,080 | 0.0013 | 0.0644 | 0.0073 |


Over the whole stream the network ranked better than the plain trees by +0.012 (95% interval +0.005 to
+0.018). That lead comes from 2018. In 2017 and 2019 the plain trees ranked better (2019: -0.0029,
interval -0.0039 to -0.0020), and they caught more fraud at 1% false alarms overall.

All of these scores are poor, and never alerting would have cost $410,698, less than any of them. Graph features made the trees
worse here. In the main experiment, simply retraining the plain trees every 12 weeks cost $281,804.

**Not deployed.** The network needs the payments of other customers at scoring time, which the live service
does not keep, and it was not tested with retraining. That is the most promising next step.

## 2. Which payments should people review?

The [review page](../README.md#review-payments) shows one payment at a time with its risk and reasons. An
answer becomes a label at once. The bank's own result replaces it when that arrives.

This study assumes that reviews are the **only** source of results after 2016: 50 a day, always correct, with
retraining every 12 weeks. "Most uncertain" means closest to the point where the model starts to flag.

| Which payments people look at | Reviewed | Frauds found | PR-AUC of the next models | Recall at 1% false alarms |
|---|---|---|---|---|
| No reviews | 0 | 0 | 0.030 (0.029 to 0.030) | 18.5% |
| Random | 51,700 | 53 | 0.032 (0.031 to 0.033) | 20.5% |
| Most uncertain | 51,700 | 1,440 | 0.097 (0.088 to 0.100) | 38.2% |
| Riskiest | 51,700 | 1,908 | 0.121 (0.120 to 0.122) | 38.0% |
| Every result known | 4,880,388 | 4,833 | 0.167 (0.165 to 0.169) | 53.1% |

Random review is nearly useless because only 1 payment in 1,000 is fraud. Uncertain-first is the usual advice,
but riskiest-first found 32% more fraud and led to better models. The page still starts with uncertain
payments, as planned; the menu switches to riskiest. PR-AUC is averaged over 12-week periods with at least 30
frauds, so it cannot be compared with the table above.

## 3. Results that never arrive

If a risky payment is blocked, nobody learns whether it was fraud. The next model then learns only from
what this one let through. Retraining every 12 weeks:

| What the next model may learn from | Total cost | PR-AUC | Price of letting payments through |
|---|---|---|---|
| Every result known | $279,734 ($274,038 to $284,702) | 0.225 | $0 |
| Blocked left out | $288,664 ($285,562 to $296,418) | 0.199 | $0 |
| Blocked counted as fraud | $786,918 ($692,705 to $859,810) | 0.024 | $0 |
| 1% let through | $293,055 ($289,352 to $296,473) | 0.193 | $1,567 |
| 5% let through | $299,474 ($293,375 to $309,872) | 0.199 | $6,500 |
| 20% let through | $313,620 ($310,129 to $316,368) | 0.208 | $25,266 |

- Missing results cost about 3%. That is less than I expected.
- **Counting blocked payments as fraud creates a loop.** The model learns its own mistakes, blocks more and
  learns those too. It ended up costing more than no model at all.
- Letting a random share through did make the ranking slightly better at 20%, but always cost more than it
  brought in. With other costs, or more fraud, this could change.

## 4. A fraudster who tries to avoid detection (simulated)

Only this project's own model was attacked. Each fraud it had caught in the validation period was changed
slightly and scored again through the real feature code.

| Change to a fraud the model had caught | Gets through | After training on evasions |
|---|---|---|
| Amount -10% | 1% | 1% |
| Amount -25% | 2% | 2% |
| Amount -50% | 5% | 5% |
| 1 h later | 4% | 2% |
| 2 h later | 7% | 3% |
| 3 h later | 11% | 6% |
| A merchant the customer knows | 59% | 43% |
| Up to 1 random mixtures | 37% | 27% |
| Up to 3 random mixtures | 67% | 51% |
| Up to 10 random mixtures | 84% | 68% |

A "random mixture" combines a smaller amount, a delay and sometimes a familiar merchant. The fraudster
stops at the first one that is allowed.

- **`is_new_merchant` is the weak spot.** Paying where the customer has paid before removes it.
- Training on simulated evasions helped, but not for free: cost on ordinary payments rose from $33,546 to $36,762.
- A practical defence is a limit on repeated attempts, since one try works far less often than ten.
- A delayed payment ignores what the customer does in the meantime, which makes delays look slightly better.

## 5. ONNX

ONNX is a common file format for models. The trees and the calibration are stored in one file.

| Check | Rows | Largest score difference | Different decisions |
|---|---|---|---|
| Latest history | 1,000,000 | 0.0000016 | 0 |
| Values exactly where trees split, and missing values | 50,000 | 0.0000022 | 0 |

| Work | XGBoost | ONNX Runtime |
|---|---|---|
| Score 1 payment | 0.277 ms | 0.0137 ms |
| Score 500 payments | 2.18 ms | 2.82 ms |
| Score 100,000 payments | 331 ms | 538 ms |
| One full answer with SHAP reasons | 2.0 ms | 1.8 ms |

The service uses ONNX for scores and refuses to start with a version that does not match. XGBoost still
provides the reasons, and is faster for large batches. Set `DRIFTGUARD_ENGINE=xgboost` to switch back.

One trap: the alert threshold equals the exact score of one payment, so rounding could flip payments right on
the line. The ONNX limit is therefore 0.001% lower.

## 6. Kubernetes

`infra/k8s` runs the service as 2 to 6 equal copies behind an ingress. Kubernetes adds a copy when they use
over 70% of the processor time they asked for, and replaces copies that stop.

The test sent 150 payments a second for 12 minutes through the ingress, and force-killed two copies on the way.

| Check | Result |
|---|---|
| Payments sent, and recorded exactly once | 108,000 of 108,000 |
| Copies killed | 2, both replaced automatically; no payment was lost, because the client sends again |
| Copies running | 2 at first, up to 6 at the busiest, then back to 2 |
| Response time in the measured 8 minutes | median 8 to 10 ms, 95% within 80 to 88 ms, 99% within 1.1 to 1.3 s |

The sending rate never changed. Copies were added when other work on the same computer slowed the service down,
so this shows that scaling works, **not** how much traffic each copy can handle. The slowest 1% include the
kills and that other work. An earlier test with the client that did not send again stopped with an error
after a kill, which is how that gap was found.

**On this computer** the WSL kernel lacks bridge networking, so the usual tools (kind, minikube, k3d) cannot
work. `infra/k8s/local` runs k3s in one container with no outside network, and joins pods with direct links.
The application files are the standard ones, but they have **not** been tried on another cluster.

It uses generated data, one PostgreSQL and one Redis. Several machines would need shared storage for the
model files, and PostgreSQL would become the limit before the service does.

## Limits of these studies

- The validation period has been used in every phase, so its scores are slightly optimistic.
- The labelling studies train on a quarter of the honest payments, each counted four times. One full run gave
  $288,128 against $283,991 this way.
- Analysts are assumed never to be wrong.

## Repeat them

| Command | Time here | Saves |
|---|---|---|
| `driftguard graph-compare` | about 3.5 hours, with a graphics card | `reports/graph_validation.json` |
| `driftguard graph-doubts` | 5 minutes | `reports/graph_doubts.json` |
| `driftguard graph-compare --stream` | about 30 minutes | `reports/graph_stream.json` |
| `driftguard study reviews` | about an hour | `reports/study_reviews.json` |
| `driftguard study blocking` | about an hour | `reports/study_blocking.json` |
| `driftguard evade` | 8 minutes | `reports/evasion_simulated.json` |
| `driftguard onnx` | 1 minute | `reports/onnx.json` |

The first three need `pip install -e ".[graph]"`. For a graphics card, install PyTorch first:
`pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu126`. All but `onnx` and `evade` need
`driftguard experiment` to have run once.
