"""Fire drill: do the checks react correctly to changes we make ourselves?

Uses April to June 2016, so nothing from the stream is looked at. The model's threshold and
calibration came from this period, so "no change" is slightly flattering.
"""

import copy
from datetime import timedelta

import numpy as np
import polars as pl

from driftguard.config import Config
from driftguard.evaluation.metrics import Costs
from driftguard.features.batch import build_features
from driftguard.features.core import FEATURES
from driftguard.monitoring.drift import check_drift
from driftguard.monitoring.performance import check_performance
from driftguard.serving.scorer import LoadedModel
from driftguard.simulation.changes import CHANGES


def _windows(rows: pl.DataFrame, start, end, days: int) -> list[pl.DataFrame]:
    step, found = timedelta(days=days), []
    while start + step <= end:
        found.append(
            rows.filter(pl.col("event_time").is_between(start, start + step, closed="left"))
        )
        start += step
    return found


def run_drill(
    transactions: pl.DataFrame,
    labels: pl.DataFrame,
    profile: dict,
    loaded: LoadedModel,
    cfg: Config,
) -> dict:
    limits = cfg.monitoring
    start, end = cfg.training.calibrate_start, cfg.split.valid_start
    history = {}
    build_features(transactions.filter(pl.col("event_time") < start), history)
    period = transactions.filter(pl.col("event_time").is_between(start, end, closed="left"))
    truth = labels.select("transaction_id", "is_fraud")
    fraud_ids = truth.filter("is_fraud")["transaction_id"]
    results = {}
    for name, change in CHANGES.items():
        changed = change(period, fraud_ids)
        built = build_features(changed, copy.deepcopy(history))
        score = loaded.model.predict_proba(built.select(loaded.model.scorer.features).to_numpy())[
            :, 1
        ]
        rows = (
            built.with_columns(score=score)
            .join(changed.select("transaction_id", "event_time"), on="transaction_id")
            .join(truth, on="transaction_id", maintain_order="left")
        )
        weekly = [
            check_drift(
                profile["bins"],
                {c: week[c].to_numpy() for c in (*FEATURES, "score")},
                limits.psi_warning,
                limits.psi_alert,
                limits.min_rows,
            )
            for week in _windows(rows, start, end, limits.drift_window_days)
        ]
        highest = {
            f: float(np.median([r["psi"] for week in weekly for r in week if r["feature"] == f]))
            for f in (*FEATURES, "score")
        }
        periods = [
            check_performance(
                p["is_fraud"].to_numpy(),
                p["score"].to_numpy(),
                p["score"].to_numpy() >= loaded.model.threshold_,
                p["amount"].to_numpy(),
                profile["pr_auc"],
                Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier),
                cfg.max_fpr,
                limits,
            )
            for p in _windows(rows, start, end, limits.performance_window_days)
        ]
        results[name] = {
            "weeks": len(weekly),
            "weeks_with_warning_or_alert": sum(
                any(r["status"] in ("warning", "alert") for r in week) for week in weekly
            ),
            "weeks_with_alert": sum(any(r["status"] == "alert" for r in w) for w in weekly),
            "median_psi": dict(sorted(highest.items(), key=lambda i: -i[1])),
            "performance": periods,
        }
    return {"simulated": True, "reference_pr_auc": profile["pr_auc"], "scenarios": results}
