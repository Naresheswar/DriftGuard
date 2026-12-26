import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from driftguard.evaluation.metrics import (
    Costs,
    FastPrAuc,
    choose_threshold,
    evaluate,
    pr_auc_interval,
    recall_at_fpr,
    total_cost,
)  # fmt: skip

COSTS = Costs(false_alarm=5, missed_fraud_multiplier=1)


def test_cost_counts_missed_amounts_and_false_alarms():
    y = np.array([True, True, False, False])
    alert = np.array([True, False, True, False])
    assert total_cost(y, alert, np.array([100.0, 40.0, 9.0, 9.0]), COSTS) == 45


def test_threshold_matches_trying_every_option():
    rng = np.random.default_rng(0)
    for _ in range(30):
        y = rng.random(80) < 0.2
        score = rng.integers(0, 10, 80).astype(float)  # many tied scores
        amounts = rng.uniform(-5, 60, 80)
        options = [*np.unique(score), np.inf]
        best = min(total_cost(y, score >= t, amounts, COSTS) for t in options)
        chosen = choose_threshold(y, score, amounts, COSTS)
        assert total_cost(y, score >= chosen, amounts, COSTS) == pytest.approx(best)


def test_never_alert_when_alerts_cost_more_than_they_save():
    y, score = np.array([False, True]), np.array([0.9, 0.1])
    assert choose_threshold(y, score, np.array([1.0, 1.0]), COSTS) == np.inf


def test_recall_respects_the_false_positive_limit():
    y = np.array([True] * 2 + [False] * 100)
    score = np.array([0.99, 0.5] + [0.9, 0.8] + [0.1] * 98)
    assert recall_at_fpr(y, score, 0.01) == 0.5
    assert recall_at_fpr(y, score, 0.02) == 1.0


def test_evaluation_refuses_a_sample_without_fraud():
    with pytest.raises(ValueError, match="both"):
        evaluate(np.zeros(3, bool), np.ones(3), np.ones(3), 0.5, COSTS, 0.01)


def test_interval_is_repeatable_and_ordered():
    rng = np.random.default_rng(1)
    y, score, who = rng.random(500) < 0.2, rng.random(500), rng.integers(0, 40, 500)
    first = pr_auc_interval(y, score, who, 50, seed=3)
    assert first == pr_auc_interval(y, score, who, 50, seed=3)
    assert first[0] < first[1]


def test_fast_pr_auc_matches_scikit_learn():
    rng = np.random.default_rng(2)
    y, score = rng.random(400) < 0.1, rng.integers(0, 30, 400) / 30  # many ties
    for _ in range(10):
        weight = rng.integers(0, 4, 400)
        expected = average_precision_score(y, score, sample_weight=weight)
        assert FastPrAuc(y, score)(weight) == pytest.approx(expected)
