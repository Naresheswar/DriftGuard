"""How well did the model do, once the true results arrived?"""

import numpy as np

from driftguard.config import Monitoring
from driftguard.evaluation.metrics import Costs, evaluate, total_cost


def check_performance(
    y: np.ndarray,
    score: np.ndarray,
    flagged: np.ndarray,
    amounts: np.ndarray,
    reference_pr_auc: float,
    costs: Costs,
    max_fpr: float,
    limits: Monitoring,
) -> dict:
    """Costs are always reported. PR-AUC needs enough frauds to mean anything."""
    result = {
        "row_count": len(y),
        "frauds": int(y.sum()),
        "alerts": int(flagged.sum()),
        "frauds_caught": int((y & flagged).sum()),
        "total_cost": total_cost(y, flagged, amounts, costs),
        "cost_if_never_alerting": total_cost(y, np.zeros_like(y), amounts, costs),
        "pr_auc": None,
        "recall_at_max_fpr": None,
        "predicted_to_actual": None,
        "status": "not enough evidence",
    }
    if result["frauds"] < limits.min_frauds:
        return result
    measured = evaluate(y, score, amounts, np.inf, costs, max_fpr)
    drop = 1 - measured["pr_auc"] / reference_pr_auc
    if drop >= limits.pr_auc_alert_drop:
        status = "alert"
    else:
        status = "warning" if drop >= limits.pr_auc_warning_drop else "ok"
    return {
        **result,
        "pr_auc": measured["pr_auc"],
        "recall_at_max_fpr": measured["recall_at_max_fpr"],
        "predicted_to_actual": float(score.sum() / y.sum()),
        "status": status,
    }
