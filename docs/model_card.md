# Model card: DriftGuard fraud model, version 1

| | |
|---|---|
| **Type** | XGBoost (259 trees, depth 7), Platt calibration, one cost-based alert threshold (0.0293) |
| **Input** | 13 features from the payment and the customer's own past: amount, amount against usual, activity in the last hour, new merchant or place, channel, time, merchant category |
| **Output** | Probability of fraud, `flag` or `allow`, and the three features that moved the score most |
| **Training data** | IBM TabFormer, synthetic, Apache 2.0. Fitted on January 2015 to March 2016, calibrated on April to June 2016 |
| **Registered as** | `driftguard-fraud` version 1 in MLflow |

## Use

**Intended:** learning, and showing how to operate a model whose data changes. A flag means "a person
should look at this payment".

**Not for:** real payments, real customers, or blocking anyone automatically. It has never seen real
data, and the API has no login.

## Results

| Period | Frauds | PR-AUC | Notes |
|---|---|---|---|
| July to December 2016 (validation) | 1,613 | 0.830 (95% interval 0.811 to 0.844) | catches 94.5% at 1% false alarms |
| The same, without payments at merchants already known for fraud | 797 | 0.658 | a fairer view of skill |
| January to October 2017 (stream) | 0 | cannot be measured | false alarms only |
| After fraud moved to in-person payments (November 2017 on) | see the report | 0.019 over the whole stream (5 models trained the same way) | see [the experiment](experiment_report.md) |

## Limits

- **It stops working when fraud changes.** It learned mostly online fraud. When fraud became in-person,
  models trained the same way scored a PR-AUC of 0.019 over the whole stream. That is above chance (about
  0.001) but cost more than having no model.
- **Synthetic shortcuts.** In this data the merchant and channel alone reach a PR-AUC of 0.743. Merchant
  category carries part of that shortcut. Expect far lower scores on real payments.
- **Drift checks did not see the harmful change.** Comparing input distributions (PSI) warned
  about harmless price rises and missed fraud changing its method. Only labelled results showed it, at
  least a week later.
- **It can be avoided.** In a simulation, 59% of caught frauds got through when paid at a merchant the
  customer already used, and 84% within ten random attempts. See the [advanced studies](advanced_studies.md).
- **Labels are assumed complete and correct after 7 days.** Real chargebacks can take months.
- **The threshold depends on assumed costs:** $5 for each false alarm and the full amount for each
  missed fraud.
- **Fairness was not tested.** The features hold no age, gender or income, but place and category can
  stand in for them, and customers with little history may be flagged more often.

## Care in use

- Retraining, silent testing, promotion rules and rollback are described in the [README](../README.md).
- Each new version needs its own reference profile. The system makes one when it promotes a model.
- The model file uses cloudpickle, which can run code when loaded. Load only files you made.
