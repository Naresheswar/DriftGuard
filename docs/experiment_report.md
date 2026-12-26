# When should a fraud model be replaced?

An experiment on the held-back stream: 1 January 2017 to 31 October 2019, about 4.9 million
transactions. All data is synthetic (IBM TabFormer).

## Short answer

1. **Retraining is essential.** Without it, the model cost more than having no model: $426,476 against
   $410,698 for never alerting.
2. **A plain 12-week schedule had the lowest average cost in all four cases.** On the real stream it cost
   $281,804. After the sudden change its lead over alerts plus rules was too small to be sure of.
3. **The strategy this project was built around, alerts plus promotion rules, came third on the real
   stream** at $315,721. It beat the schedule in 0 of 5 seeds.
4. The reasons are two design mistakes that can be fixed (below). They were found on the test
   stream, so a fix needs new data to be proven and is not claimed here.

## Question

Four ways to handle change, on the same transactions:

| Strategy | When it trains | When the new model goes live |
|---|---|---|
| never retrain | never | - |
| on schedule | every 12 weeks | at once |
| on alert | after a drift or performance alert, at most every 28 days | at once |
| on alert + rules | the same | after a silent test of 14 to 56 days, if all six rules pass |

"On alert + rules" is what the live system does.

## Method

- **Time order.** The stream is replayed week by week. A label can be used 7 days after its
  transaction. A test flips every label that was not yet known and checks that no earlier decision
  changes.
- **Same parts as the live system.** Features, training, drift checks, performance checks and
  promotion rules are the same functions. Only storage differs (arrays instead of PostgreSQL).
- **Same start.** For each seed, every strategy starts with the same model, trained at the start of
  the stream with the settings found in Phase 2.
- **Five seeds** change which customers are held out for calibration and XGBoost's randomness. The
  data is the same, so the seed range shows training luck only. The 95% intervals resample whole
  customers and show how much depends on who was hit by fraud.
- **Changes.** The first case adds nothing: fraud in this data really does move from online to in-person
  payments when it returns in November 2017. The other three add a **simulated** change on 1 July
  2018, on top of the real stream.

| Simulated change | What happens |
|---|---|
| sudden | in-person fraud becomes online fraud at the same merchants, all at once |
| gradual | the same, with the share growing from 0 to 100% over 182 days |
| harmless | every amount rises by 50%; fraud behaves as before |

- **Measures.** PR-AUC is the main one. Cost is $5 for each false alarm (an assumption) plus the full
  amount of each missed fraud. Scores from several model versions are pooled, so PR-AUC also
  rewards versions whose probabilities agree with each other.
- **Fixed in advance.** The design is in `configs/base.yaml` and was written before any model was
  scored on the stream after April 2017. The dates were chosen from monthly fraud counts. One
  training setting was also changed from those counts: calibration uses up to 400 frauds and
  refuses below 100, because early 2018 has fewer than 400.
- **Nothing was adjusted afterwards.** Weak results below are reported as they came out.

To repeat it (about 2 hours on 16 processors): `driftguard experiment`. Finished runs are kept
in `data/processed/experiment`; delete that folder to start again.

## Results

Each cell shows the average over 5 seeds, with the lowest and highest in brackets.

![Monthly cost of each strategy](monthly_cost.png)

<!-- results:start -->

### Change: none (real stream), whole stream

4,833 frauds. Never alerting would cost $410,698.

| Strategy | PR-AUC | Recall at 1% FPR | Total cost ($) | Predicted / actual fraud | Alerts | Models replaced | New models rejected |
|---|---|---|---|---|---|---|---|
| never retrain | 0.019 (0.019 to 0.020) | 18.2% (17.0% to 19.2%) | 426,476 (407,874 to 451,769) | 0.59 (0.56 to 0.62) | 10,274 | 0.0 | 0.0 |
| on schedule | 0.173 (0.170 to 0.177) | 57.6% (57.3% to 58.0%) | 281,804 (276,906 to 288,128) | 0.90 (0.85 to 0.94) | 13,437 | 12.0 | 0.0 |
| on alert | 0.132 (0.111 to 0.144) | 56.7% (53.9% to 58.5%) | 301,589 (277,411 to 326,432) | 0.75 (0.62 to 0.85) | 11,677 | 8.8 (8.0 to 10.0) | 0.0 |
| on alert + rules | 0.112 (0.101 to 0.121) | 48.3% (47.4% to 49.1%) | 315,721 (300,974 to 329,633) | 0.95 (0.75 to 1.08) | 14,757 | 2.2 (2.0 to 3.0) | 11.0 (7.0 to 16.0) |

| Cost comparison | Change | 95% interval over customers | Cheaper in |
|---|---|---|---|
| on alert + rules against never retrain | -$110,755 | -$132,697 to -$90,241 | 5 of 5 seeds |
| on alert + rules against on schedule | $33,917 | $26,138 to $41,638 | 0 of 5 seeds |
| on alert + rules against on alert | $14,132 | $5,064 to $23,243 | 0 of 5 seeds |
| on schedule against never retrain | -$144,672 | -$168,053 to -$121,660 | 5 of 5 seeds |

### Change: sudden (simulated), after the change

3,431 frauds. Never alerting would cost $288,801.

| Strategy | PR-AUC | Recall at 1% FPR | Total cost ($) | Predicted / actual fraud | Alerts | Models replaced | New models rejected |
|---|---|---|---|---|---|---|---|
| never retrain | 0.594 (0.588 to 0.602) | 82.7% (82.3% to 83.5%) | 89,785 (85,826 to 94,775) | 0.78 (0.76 to 0.82) | 6,704 | 0.0 | 0.0 |
| on schedule | 0.714 (0.708 to 0.724) | 87.7% (87.2% to 88.3%) | 77,175 (73,103 to 80,659) | 0.98 (0.93 to 1.00) | 6,757 | 6.0 | 0.0 |
| on alert | 0.348 (0.215 to 0.539) | 60.5% (50.8% to 74.3%) | 150,788 (122,090 to 183,545) | 0.52 (0.43 to 0.70) | 5,501 | 0.2 (0.0 to 1.0) | 0.0 |
| on alert + rules | 0.656 (0.506 to 0.701) | 82.8% (70.5% to 86.7%) | 81,745 (66,462 to 114,925) | 0.89 (0.74 to 1.03) | 6,590 | 1.4 (1.0 to 2.0) | 5.0 (0.0 to 8.0) |

| Cost comparison | Change | 95% interval over customers | Cheaper in |
|---|---|---|---|
| on alert + rules against never retrain | -$8,040 | -$14,866 to -$1,416 | 4 of 5 seeds |
| on alert + rules against on schedule | $4,570 | -$166 to $10,100 | 3 of 5 seeds |
| on alert + rules against on alert | -$69,043 | -$79,328 to -$59,359 | 5 of 5 seeds |
| on schedule against never retrain | -$12,611 | -$21,732 to -$3,764 | 5 of 5 seeds |

### Change: gradual (simulated), after the change

3,431 frauds. Never alerting would cost $288,801.

| Strategy | PR-AUC | Recall at 1% FPR | Total cost ($) | Predicted / actual fraud | Alerts | Models replaced | New models rejected |
|---|---|---|---|---|---|---|---|
| never retrain | 0.483 (0.478 to 0.489) | 71.3% (70.4% to 72.0%) | 125,236 (121,558 to 130,593) | 0.71 (0.68 to 0.74) | 6,329 | 0.0 | 0.0 |
| on schedule | 0.599 (0.592 to 0.604) | 80.5% (79.7% to 81.0%) | 104,491 (101,330 to 105,829) | 0.97 (0.91 to 1.01) | 8,077 | 6.0 | 0.0 |
| on alert | 0.335 (0.225 to 0.491) | 61.1% (52.6% to 74.1%) | 157,831 (132,634 to 183,810) | 0.53 (0.43 to 0.81) | 5,586 | 0.2 (0.0 to 1.0) | 0.0 |
| on alert + rules | 0.452 (0.399 to 0.485) | 68.9% (64.6% to 71.5%) | 137,496 (122,505 to 158,444) | 0.95 (0.86 to 1.07) | 9,157 | 3.0 (1.0 to 4.0) | 1.2 (0.0 to 2.0) |

| Cost comparison | Change | 95% interval over customers | Cheaper in |
|---|---|---|---|
| on alert + rules against never retrain | $12,260 | $1,960 to $22,997 | 1 of 5 seeds |
| on alert + rules against on schedule | $33,005 | $26,841 to $39,690 | 0 of 5 seeds |
| on alert + rules against on alert | -$20,335 | -$28,619 to -$12,680 | 5 of 5 seeds |
| on schedule against never retrain | -$20,744 | -$31,502 to -$9,412 | 5 of 5 seeds |

### Change: harmless (simulated), after the change

3,431 frauds. Never alerting would cost $433,201.

| Strategy | PR-AUC | Recall at 1% FPR | Total cost ($) | Predicted / actual fraud | Alerts | Models replaced | New models rejected |
|---|---|---|---|---|---|---|---|
| never retrain | 0.027 (0.026 to 0.028) | 16.2% (15.0% to 16.7%) | 427,572 (417,231 to 441,348) | 0.66 (0.63 to 0.70) | 8,493 | 0.0 | 0.0 |
| on schedule | 0.261 (0.257 to 0.267) | 62.2% (62.0% to 62.5%) | 214,683 (211,535 to 218,989) | 0.98 (0.90 to 1.02) | 12,200 | 6.0 | 0.0 |
| on alert | 0.227 (0.216 to 0.238) | 58.7% (55.0% to 60.6%) | 251,500 (218,323 to 281,097) | 0.72 (0.52 to 0.86) | 8,043 | 2.4 (1.0 to 4.0) | 0.0 |
| on alert + rules | 0.225 (0.217 to 0.231) | 58.4% (57.0% to 59.6%) | 233,242 (219,342 to 242,275) | 0.99 (0.67 to 1.20) | 11,508 | 2.2 (1.0 to 3.0) | 3.6 (1.0 to 5.0) |

| Cost comparison | Change | 95% interval over customers | Cheaper in |
|---|---|---|---|
| on alert + rules against never retrain | -$194,330 | -$227,917 to -$162,823 | 5 of 5 seeds |
| on alert + rules against on schedule | $18,559 | $11,595 to $25,908 | 0 of 5 seeds |
| on alert + rules against on alert | -$18,259 | -$28,931 to -$7,797 | 4 of 5 seeds |
| on schedule against never retrain | -$212,889 | -$249,698 to -$178,751 | 5 of 5 seeds |

<!-- results:end -->

## What went wrong, and why

### The calibration rule blocked better models for about six months

When fraud returned in a new form in late 2017, alerts fired and new models were trained every 28 days.
In four of the five seeds, seven in a row were rejected, from December 2017 to June 2018. After the first
one, every rejection was for calibration alone: the new models were cheaper and ranked better, but
predicted less than half of the actual fraud, because most of their training data came from months with
little or none.

A model with badly scaled probabilities can still be a large improvement on a model that no longer
works. The rule should compare calibration with the live model, not with a fixed range.

### Alerts went quiet when a weak model was live

Each model is compared with its own normal result. In the "on alert" strategy, a model trained in
spring 2018 had a normal PR-AUC of only 0.16 to 0.27. After the sudden change its 4-week scores ranged
from 0.13 to 0.43 (checked for two seeds). That was fine by its own standard, so nothing fired for 16
months in 4 of 5 seeds. The scheduled models
reached 0.71 on the same transactions.

"Not worse than before" is not the same as "as good as possible". Regular retraining finds
improvements that no alert will ever ask for.

### Drift checks on the inputs never raised an alert

In all 80 runs the PSI check produced no alert. Fraud is about 0.1% of payments, so even a complete
change in fraud hardly moves the overall mix. Every alert came from labelled results.

### What the rules did achieve

With the same alerts, adding the rules cut the cost in all three simulated cases ($18,259 to $69,043
less) but raised it on the real stream ($14,132 more). They also replaced the model far less often: 2.2
times on the real stream against 8.8.

### The harmless change

A 50% price rise caused no drift alert. After it, "on alert + rules" replaced the model 2.2 times on
average, about the same as without the price rise (2.0). So the harmless change did not add promotions
in this experiment. In the separate drill on 2016 data, a model trained after the same change did pass the
rules, because newer data helped. The goal of "no promotion after a harmless change" is therefore met
by the triggers, not by the rules.

## Limits

- One synthetic data set and one stream. The five seeds repeat the training, not the history.
- **The simulated harmful changes are easier than intended.** Moving fraud online brings back
  something close to the 2016 pattern, which the very first model had learned. That is why
  "never retrain" does well after them. A completely new pattern would be a harder test.
- Only a 12-week schedule was tried. Other intervals, and a schedule combined with rules, were not.
- The $5 false-alarm cost is assumed. Retraining, review staff and the risk of a broken training job
  are not in the cost, and the last one is the main reason to have promotion rules at all.
- PR-AUC pools scores from different model versions, which penalises strategies that switch between
  models with different scales.

## What I would change next

1. Retrain on a schedule, and keep alerts for emergencies.
2. Keep the rules as protection against broken models, but judge calibration against the live model.
3. Compare each model with the best recent result, not with its own first result.
4. Test these changes on data that was not used here.
