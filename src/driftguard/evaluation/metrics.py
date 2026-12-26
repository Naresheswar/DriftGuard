"""Metrics suited to rare fraud, and threshold choice based on money."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve


@dataclass(frozen=True)
class Costs:
    false_alarm: float
    missed_fraud_multiplier: float

    def missed(self, amounts: np.ndarray) -> np.ndarray:
        return np.clip(amounts, 0, None) * self.missed_fraud_multiplier


def recall_at_fpr(y: np.ndarray, score: np.ndarray, max_fpr: float) -> float:
    """Best share of fraud caught while flagging at most `max_fpr` of honest payments."""
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    return float(tpr[fpr <= max_fpr].max())


def total_cost(y: np.ndarray, alert: np.ndarray, amounts: np.ndarray, costs: Costs) -> float:
    missed = costs.missed(amounts)[y & ~alert].sum()
    return float(missed + costs.false_alarm * (~y & alert).sum())


def choose_threshold(
    y: np.ndarray,
    score: np.ndarray,
    amounts: np.ndarray,
    costs: Costs,
    weight: np.ndarray | None = None,
) -> float:
    """Cheapest threshold, where an alert means score >= threshold. inf = never alert.

    `weight` is how many real payments each row stands for, when some results were hidden.
    """
    weight = np.ones(len(y)) if weight is None else weight
    order = np.argsort(-score, kind="stable")
    s, fraud = score[order], y[order]
    saved = np.cumsum(np.where(fraud, (costs.missed(amounts) * weight)[order], 0.0))
    spent = np.cumsum(np.where(fraud, 0.0, costs.false_alarm * weight[order]))
    # Equal scores must be alerted together, so only cut at the end of each tied group.
    cuts = np.flatnonzero(np.append(s[1:] != s[:-1], True))
    benefit = (saved - spent)[cuts]
    best = int(np.argmax(benefit))
    return float(s[cuts[best]]) if benefit[best] > 0 else float("inf")


class FastPrAuc:
    """PR-AUC for many reweightings of the same rows. Sorts once, so it is much faster."""

    def __init__(self, y: np.ndarray, score: np.ndarray):
        self.order = np.argsort(-score, kind="stable")
        s = score[self.order]
        self.fraud = y[self.order]
        self.cuts = np.flatnonzero(np.append(s[1:] != s[:-1], True))  # tied scores count together

    def __call__(self, weight: np.ndarray) -> float:
        w = weight[self.order]
        caught = np.cumsum(w * self.fraud)[self.cuts]
        flagged = np.cumsum(w)[self.cuts]
        precision = caught / np.maximum(flagged, 1)
        return float(np.sum(np.diff(caught, prepend=0) * precision) / caught[-1])


def pr_auc_interval(
    y: np.ndarray, score: np.ndarray, customers: np.ndarray, samples: int, seed: int
) -> tuple[float, float] | None:
    """95% interval from resampling whole customers, since one person's rows are related."""
    ids, position = np.unique(customers, return_inverse=True)
    rng = np.random.default_rng(seed)
    pr_auc = FastPrAuc(y, score)
    values = []
    for _ in range(samples):
        picks = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
        weight = picks[position]
        if weight[y].sum() and weight[~y].sum():
            values.append(pr_auc(weight))
    if not values:
        return None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def evaluate(
    y: np.ndarray, score: np.ndarray, amounts: np.ndarray, threshold: float,
    costs: Costs, max_fpr: float,
) -> dict:  # fmt: skip
    if not y.any() or y.all():
        raise ValueError("Evaluation needs both fraud and honest rows")
    alert = score >= threshold
    caught = int((y & alert).sum())
    return {
        "rows": len(y),
        "frauds": int(y.sum()),
        "no_skill_pr_auc": float(y.mean()),
        "pr_auc": float(average_precision_score(y, score)),
        "recall_at_max_fpr": recall_at_fpr(y, score, max_fpr),
        "threshold": threshold if np.isfinite(threshold) else None,
        "alerts": int(alert.sum()),
        "frauds_caught": caught,
        "precision": caught / int(alert.sum()) if alert.any() else None,
        "total_cost": total_cost(y, alert, amounts, costs),
        "cost_if_never_alerting": total_cost(y, np.zeros_like(y), amounts, costs),
    }


def calibration(y: np.ndarray, probability: np.ndarray) -> dict:
    """Do predicted probabilities match what happened?

    `predicted_to_actual` should be near 1. `brier_skill` above 0 beats always predicting
    the average fraud rate. The table groups rows by predicted probability.
    """
    brier = float(np.mean((probability - y) ** 2))
    base = y.mean()
    # Most rows score near zero, so equal-sized groups would hide the risky end.
    edges = [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 0.9]
    group = np.digitize(probability, edges) - 1
    table = [
        {
            "from": edges[g],
            "rows": int((group == g).sum()),
            "mean_predicted": float(probability[group == g].mean()),
            "actual_rate": float(y[group == g].mean()),
        }
        for g in np.unique(group)
    ]
    return {
        "brier": brier,
        "brier_skill": float(1 - brier / (base * (1 - base))),
        "predicted_to_actual": float(probability.sum() / y.sum()),
        "table": table,
    }


def paired_pr_auc_gain(
    y: np.ndarray, new: np.ndarray, old: np.ndarray, customers: np.ndarray, samples: int, seed: int
) -> dict:
    """PR-AUC of `new` minus `old`, comparing both on the same resampled customers."""
    ids, position = np.unique(customers, return_inverse=True)
    rng = np.random.default_rng(seed)
    new_auc, old_auc = FastPrAuc(y, new), FastPrAuc(y, old)
    gains = []
    for _ in range(samples):
        weight = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))[position]
        if weight[y].sum() and weight[~y].sum():
            gains.append(new_auc(weight) - old_auc(weight))
    low, high = np.percentile(gains, [2.5, 97.5])
    gain = average_precision_score(y, new) - average_precision_score(y, old)
    return {"gain": float(gain), "low": float(low), "high": float(high)}
