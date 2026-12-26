import math
from pathlib import Path

import numpy as np
import pytest

from driftguard.config import load_config
from driftguard.evaluation.metrics import Costs
from driftguard.monitoring.drift import build_profile, check_drift, psi
from driftguard.monitoring.performance import check_performance

LIMITS = load_config(Path("configs/base.yaml")).monitoring


def status(profile, **columns):
    columns = {k: np.asarray(v, float) for k, v in columns.items()}
    return check_drift(profile, columns, 0.1, 0.25, 1000)[0]


def test_psi_matches_a_hand_calculation():
    expected = (0.6 - 0.5) * math.log(0.6 / 0.5) + (0.4 - 0.5) * math.log(0.4 / 0.5)
    assert psi(np.array([0.5, 0.5]), np.array([0.6, 0.4])) == pytest.approx(expected)
    assert psi(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == 0


def test_same_distribution_is_ok_and_a_shift_is_an_alert():
    rng = np.random.default_rng(0)
    profile = build_profile({"amount": rng.normal(size=20_000)})
    assert status(profile, amount=rng.normal(size=5000))["status"] == "ok"
    assert status(profile, amount=rng.normal(1, 1, 5000))["status"] == "alert"


def test_new_category_and_missing_values_count_as_change():
    profile = build_profile({"mcc": np.repeat([1.0, 2.0], 5000)})
    assert status(profile, mcc=np.repeat([1, 2, 3], 1000))["status"] == "alert"
    assert status(profile, mcc=np.repeat([1, 2, np.nan], 1000))["status"] == "alert"


def test_too_few_rows_is_not_judged():
    profile = build_profile({"amount": np.random.default_rng(0).normal(size=5000)})
    got = status(profile, amount=np.full(999, 50))
    assert (got["psi"], got["status"]) == (None, "not enough evidence")


def performance(frauds, good_scores, reference=1.0):
    y = np.zeros(2000, bool)
    y[:frauds] = True
    score = np.where(y, 0.9, 0.1) if good_scores else np.linspace(0, 1, 2000)
    amounts = np.full(2000, 100.0)
    return check_performance(y, score, score >= 0.5, amounts, reference, Costs(5, 1), 0.01, LIMITS)


def test_performance_status():
    assert performance(50, True)["status"] == "ok"
    assert performance(50, False)["status"] == "alert"


def test_period_without_enough_fraud_reports_costs_but_no_pr_auc():
    got = performance(0, False)
    assert (got["status"], got["pr_auc"]) == ("not enough evidence", None)
    assert got["alerts"] == 1000
    assert got["total_cost"] == 5000
    assert got["cost_if_never_alerting"] == 0
    assert performance(29, True)["pr_auc"] is None
