import numpy as np
import pytest

from driftguard.evaluation.metrics import Costs, calibration, paired_pr_auc_gain
from driftguard.features.core import FEATURES
from driftguard.models.fraud_model import FraudModel, LogisticScorer, RuleScorer, XgboostScorer

COSTS = Costs(false_alarm=5, missed_fraud_multiplier=1)
XGB = {"n_estimators": 30, "max_depth": 3, "scale_pos_weight": 40, "random_state": 0}


def sample(seed, rows=20_000):
    """Rare fraud driven by amount_vs_usual, with gaps like those in real history."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, len(FEATURES)))
    x[:, FEATURES.index("amount_vs_usual")] = rng.lognormal(0, 1, rows)
    x[:, FEATURES.index("hour")] = rng.integers(0, 24, rows)
    x[:, FEATURES.index("weekday")] = rng.integers(1, 8, rows)
    x[:, FEATURES.index("mcc")] = rng.choice([5411, 5812], rows)
    risk = 1 / (1 + np.exp(5 - 1.5 * np.log(x[:, FEATURES.index("amount_vs_usual")])))
    y = rng.random(rows) < risk
    x[rng.random(rows) < 0.05, FEATURES.index("amount_z")] = np.nan
    return x, y, rng.uniform(1, 200, rows)


@pytest.fixture(
    scope="module",
    params=[RuleScorer(FEATURES), LogisticScorer(FEATURES), XgboostScorer(FEATURES, XGB)],
    ids=["rule", "logistic", "xgboost"],
)
def model(request):
    x, y, _ = sample(1)
    return FraudModel(request.param).fit(x, y).calibrate(*sample(2), COSTS)


def test_calibration_makes_probabilities_match_reality(model):
    x, y, _ = sample(3)
    ratio = calibration(y, model.predict_proba(x)[:, 1])["predicted_to_actual"]
    assert ratio == pytest.approx(1, abs=0.2)


def test_calibration_keeps_the_ranking(model):
    x, _, _ = sample(3)
    order = np.argsort(model.uncalibrated(x), kind="stable")
    assert (np.diff(model.predict_proba(x)[order, 1]) >= 0).all()


def test_one_row_scores_the_same_as_the_whole_table(model):
    """Live scoring sends single rows; training used one large table."""
    x, _, _ = sample(3, rows=50)
    alone = np.concatenate([model.predict_proba(row[None])[:, 1] for row in x])
    np.testing.assert_allclose(alone, model.predict_proba(x)[:, 1], rtol=1e-9)


def test_decision_follows_the_threshold(model):
    x, _, _ = sample(3)
    expected = model.predict_proba(x)[:, 1] >= model.threshold_
    assert (model.predict(x) == expected).all()


def test_unseen_category_does_not_crash(model):
    x, _, _ = sample(3, rows=5)
    x[:, FEATURES.index("mcc")] = 9999
    assert np.isfinite(model.predict_proba(x)).all()


def test_reversed_scores_are_refused():
    x, y, amounts = sample(1)
    with pytest.raises(ValueError, match="reversed"):
        FraudModel(RuleScorer(FEATURES)).fit(x, y).calibrate(x, ~y, amounts, COSTS)


def test_paired_gain_is_zero_for_identical_scores():
    _, y, score = sample(1, rows=2000)
    gain = paired_pr_auc_gain(y, score, score, np.arange(2000) % 50, 10, 0)
    assert gain == {"gain": 0, "low": 0, "high": 0}
