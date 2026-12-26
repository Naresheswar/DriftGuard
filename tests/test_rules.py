"""The promotion exam, on made-up scores where the right answer is known."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from driftguard.config import load_config
from driftguard.evaluation.metrics import Costs
from driftguard.lifecycle.retrain import held_out
from driftguard.lifecycle.rules import Paired, judge, test_period

LIMITS = load_config(Path("configs/base.yaml")).lifecycle
COSTS = Costs(5, 1)


def pairs(new_catches: float, old_catches: float, frauds: int = 200, seed: int = 0) -> Paired:
    """Each model flags a fixed share of the frauds and 20 honest payments."""
    rng = np.random.default_rng(seed)
    y = np.arange(20_000) < frauds

    def answers(share: float) -> tuple[np.ndarray, np.ndarray]:
        flag = np.where(y, np.cumsum(y) <= share * frauds, False)
        flag[-20:] = True
        return np.where(flag, 0.8, 0.001), flag

    return Paired(
        y, np.full(len(y), 100.0), rng.integers(500, size=len(y)),
        *answers(new_catches), *answers(old_catches),
    )  # fmt: skip


def decide(p: Paired, coverage=1.0, ms=5.0) -> tuple[bool, set[str]]:
    result = judge(p, coverage, ms, COSTS, LIMITS, seed=1)
    return result["passed"], {r["rule"] for r in result["rules"] if not r["passed"]}


def test_a_clearly_better_model_passes():
    assert decide(pairs(0.9, 0.5)) == (True, set())


def test_a_worse_or_equal_model_fails():
    assert "cheaper" in decide(pairs(0.5, 0.9))[1]
    assert decide(pairs(0.7, 0.7))[1] == {"cheaper", "saving is not luck"}


def test_a_saving_that_rests_on_one_payment_fails():
    p = pairs(0.5, 0.5)
    amounts, new_flag = p.amounts.copy(), p.new_flag.copy()
    amounts[199], new_flag[199] = 50_000, True  # one huge fraud, caught only by the new model
    passed, failed = decide(replace(p, amounts=amounts, new_flag=new_flag))
    assert not passed
    assert failed == {"saving is not luck"}


@pytest.mark.parametrize("factor", [0.1, 1.24])
def test_a_miscalibrated_model_fails(factor):
    p = pairs(0.9, 0.5)
    # 0.1: far too low. Otherwise add enough to honest payments to predict over twice the fraud.
    score = p.new_score * factor if factor < 1 else np.where(p.y, p.new_score, 0.02)
    assert "calibration" in decide(replace(p, new_score=score))[1]


def test_a_worse_ranking_fails_even_if_cheaper():
    p = pairs(0.9, 0.5)
    score = np.where(p.new_flag & p.y, 0.8, 0.001)
    score[1000:1300] = 0.9  # ranked above every fraud
    assert "ranking" in decide(replace(p, new_score=score))[1]


def test_a_slow_model_or_missing_answers_fail():
    assert decide(pairs(0.9, 0.5), ms=21)[1] == {"speed"}
    assert decide(pairs(0.9, 0.5), coverage=0.98)[1] == {"coverage"}


def test_the_period_is_the_first_with_enough_days_and_frauds():
    assert test_period([10] * 30, LIMITS) == 14  # enough frauds on day 5, but too few days
    assert test_period([2] * 30, LIMITS) == 25
    assert test_period([2] * 24, LIMITS) is None
    assert test_period([0] * 56 + [100], LIMITS) is None  # too late


def test_later_days_never_change_the_period():
    """Otherwise waiting longer could be used to get a second chance."""
    days = [3] * 20
    assert test_period(days, LIMITS) == test_period([*days, 50, 0, 7], LIMITS) == 17


def test_held_out_customers_are_whole():
    customers = pl.Series(np.repeat(np.arange(50), 10))
    aside = held_out(customers, 0.2, seed=1)
    assert aside.sum() == 100
    assert not set(customers.filter(aside)) & set(customers.filter(~aside))
