"""The fixed exam a new model must pass. Every rule must pass; nobody can overrule it."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score

from driftguard.config import Lifecycle
from driftguard.evaluation.metrics import Costs


@dataclass(frozen=True)
class Paired:
    """Both models' answers for the same transactions."""

    y: np.ndarray
    amounts: np.ndarray
    customers: np.ndarray
    new_score: np.ndarray
    new_flag: np.ndarray
    old_score: np.ndarray
    old_flag: np.ndarray


def row_costs(y: np.ndarray, flag: np.ndarray, amounts: np.ndarray, costs: Costs) -> np.ndarray:
    return np.where(y & ~flag, costs.missed(amounts), 0) + costs.false_alarm * (~y & flag)


def cost_change_interval(
    change: np.ndarray, customers: np.ndarray, seed: int, samples: int = 2000
) -> tuple[float, float]:
    """95% interval for (new cost - old cost), resampling whole customers."""
    _, position = np.unique(customers, return_inverse=True)
    totals = np.bincount(position, weights=change)
    rng = np.random.default_rng(seed)
    draws = [totals[rng.integers(len(totals), size=len(totals))].sum() for _ in range(samples)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def judge(
    pairs: Paired, coverage: float, scoring_ms: float, costs: Costs, limits: Lifecycle, seed: int
) -> dict:
    """Compare the models. Call only with enough frauds; see `test_period`."""
    y = pairs.y
    new = row_costs(y, pairs.new_flag, pairs.amounts, costs)
    old = row_costs(y, pairs.old_flag, pairs.amounts, costs)
    low, high = cost_change_interval(new - old, pairs.customers, seed)
    saving = 1 - new.sum() / old.sum() if old.sum() else 0.0
    new_auc = float(average_precision_score(y, pairs.new_score))
    old_auc = float(average_precision_score(y, pairs.old_score))
    ratio = float(pairs.new_score.sum() / y.sum())
    smallest, largest = limits.calibration_range

    def rule(name: str, passed: bool, found: str, needed: str) -> dict:
        return {"rule": name, "passed": bool(passed), "found": found, "needed": needed}

    rules = [
        rule(
            "cheaper",
            saving >= limits.min_cost_saving,
            f"{saving:.1%} saved (${old.sum():,.0f} to ${new.sum():,.0f})",
            f"at least {limits.min_cost_saving:.0%}",
        ),
        rule(
            "saving is not luck",
            high < 0,
            f"cost change ${low:,.0f} to ${high:,.0f}",
            "95% interval entirely below $0",
        ),
        rule(
            "ranking",
            new_auc >= old_auc - limits.max_pr_auc_loss,
            f"PR-AUC {new_auc:.3f} against {old_auc:.3f}",
            f"no more than {limits.max_pr_auc_loss} lower",
        ),
        rule(
            "calibration",
            smallest <= ratio <= largest,
            f"predicts {ratio:.2f}x the actual fraud",
            f"{smallest} to {largest}",
        ),
        rule(
            "speed",
            scoring_ms <= limits.max_scoring_ms,
            f"{scoring_ms:.1f} ms",
            f"at most {limits.max_scoring_ms} ms",
        ),
        rule(
            "coverage",
            coverage >= limits.min_coverage,
            f"{coverage:.2%} of transactions scored",
            f"at least {limits.min_coverage:.0%}",
        ),
    ]
    return {
        "passed": all(r["passed"] for r in rules),
        "rules": rules,
        "frauds": int(y.sum()),
        "rows": len(y),
    }


def test_period(daily_frauds: list[int], limits: Lifecycle) -> int | None:
    """How many days to judge on: the first length with enough days and enough frauds.

    The length depends only on how much evidence exists, never on who is winning. Checking
    daily and stopping at the first good result would promote models that were just lucky.
    """
    total = 0
    for day, frauds in enumerate(daily_frauds[: limits.test_max_days], start=1):
        total += frauds
        if day >= limits.test_min_days and total >= limits.min_frauds:
            return day
    return None


test_period.__test__ = False  # the name is not a pytest test
