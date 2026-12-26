"""Fire drill for replacement: does the exam promote and reject the right models?

Uses 2016 only. A simulated change starts on 1 July. On 1 September each new model is trained
on what was known then, and tested on the transactions that follow.
"""

import copy
import time
from datetime import datetime, timedelta

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from driftguard.config import Config
from driftguard.data.load import ORDER
from driftguard.evaluation.metrics import Costs
from driftguard.features.batch import build_features
from driftguard.features.core import CustomerState
from driftguard.lifecycle.retrain import fit_challenger
from driftguard.lifecycle.rules import Paired, cost_change_interval, judge, row_costs, test_period
from driftguard.models.fraud_model import FraudModel
from driftguard.serving.scorer import LoadedModel
from driftguard.simulation.changes import CHANGES

CHANGE_AT = datetime(2016, 7, 1)
TRAIN_AT = datetime(2016, 9, 1)


def exam(rows: pl.DataFrame, new: FraudModel, old: FraudModel, cfg: Config) -> dict:
    """The same test period and rules as the live process. `rows` start when the test does."""
    start = TRAIN_AT
    day = (pl.col("event_time") - start).dt.total_days()
    counts = dict(rows.filter("is_fraud").group_by(day.alias("d")).len().iter_rows())
    days = int(rows.select(day.max()).item()) + 1
    length = test_period([counts.get(d, 0) for d in range(days)], cfg.lifecycle)
    if length is None:
        return {"passed": False, "reason": "not enough evidence", "rules": []}
    in_test = pl.col("event_time") < start + timedelta(days=length)
    used, later = rows.filter(in_test), rows.filter(~in_test)

    def answers(model: FraudModel) -> tuple[np.ndarray, np.ndarray]:
        return _answers(model, used)

    one = used.select(new.scorer.features).head(1).to_numpy()
    times = []
    for _ in range(200):
        started = time.perf_counter()
        new.predict_proba(one)
        times.append((time.perf_counter() - started) * 1000)
    pairs = Paired(
        used["is_fraud"].to_numpy(), used["amount"].to_numpy(), used["customer_id"].to_numpy(),
        *answers(new), *answers(old),
    )  # fmt: skip
    costs = Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier)
    speed = float(np.percentile(times, 95))
    return {
        "test_days": length,
        **judge(pairs, 1.0, speed, costs, cfg.lifecycle, cfg.seed),
        "afterwards": _afterwards(later, new, old, costs, cfg.seed),
    }


def _answers(model: FraudModel, rows: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    score = model.predict_proba(rows.select(model.scorer.features).to_numpy())[:, 1]
    return score, score >= model.threshold_


def _afterwards(
    rows: pl.DataFrame, new: FraudModel, old: FraudModel, costs: Costs, seed: int
) -> dict:
    """Was the decision right? Uses only the months after the test, which the rules never saw."""
    y, amounts = rows["is_fraud"].to_numpy(), rows["amount"].to_numpy()
    (new_score, new_flag), (old_score, old_flag) = _answers(new, rows), _answers(old, rows)
    new_cost = row_costs(y, new_flag, amounts, costs)
    old_cost = row_costs(y, old_flag, amounts, costs)
    return {
        "until": str(rows["event_time"].max().date()),
        "frauds": int(y.sum()),
        "old_cost": float(old_cost.sum()),
        "new_cost": float(new_cost.sum()),
        "cost_change_95_interval": cost_change_interval(
            new_cost - old_cost, rows["customer_id"].to_numpy(), seed
        ),
        "old_pr_auc": float(average_precision_score(y, old_score)),
        "new_pr_auc": float(average_precision_score(y, new_score)),
    }


def run_lifecycle_drill(
    transactions: pl.DataFrame,
    labels: pl.DataFrame,
    features: pl.DataFrame,
    champion: LoadedModel,
    cfg: Config,
) -> dict:
    old, truth = champion.model, labels.select("transaction_id", "is_fraud")
    facts = ("transaction_id", "customer_id", "event_time")
    seen = transactions.filter(pl.col("event_time") < cfg.split.stream_start)
    history: dict[int, CustomerState] = {}
    build_features(seen.filter(pl.col("event_time") < CHANGE_AT), history)
    before = seen.filter(
        pl.col("event_time").is_between(
            TRAIN_AT - timedelta(days=cfg.lifecycle.train_days), CHANGE_AT, closed="left"
        )
    )
    before = before.select(facts).join(features, on="transaction_id", maintain_order="left")
    period = seen.filter(pl.col("event_time") >= CHANGE_AT)
    fraud_ids = truth.filter("is_fraud")["transaction_id"]
    known = pl.col("event_time") < TRAIN_AT - cfg.label_delay
    results = {}

    def add(name: str, rows: pl.DataFrame, new: FraudModel) -> None:
        test = rows.filter(pl.col("event_time") >= TRAIN_AT)
        results[name] = exam(test, new, old, cfg)
        print(f"  {name}: {'promoted' if results[name]['passed'] else 'rejected'}")

    for name, change in CHANGES.items():
        changed = change(period, fraud_ids)
        after = changed.select(facts).join(
            build_features(changed, copy.deepcopy(history)), on="transaction_id"
        )
        rows = pl.concat([before, after]).join(truth, on="transaction_id").sort(ORDER)
        add(name, rows, fit_challenger(rows.filter(known), old.scorer, cfg))
        if name == "no change":
            # A broken training job: labels attached to the wrong transactions.
            mixed = rows.filter(known).with_columns(
                pl.col("is_fraud").shuffle(seed=cfg.training.seed)
            )
            try:
                add("broken model (labels shuffled)", rows, fit_challenger(mixed, old.scorer, cfg))
            except ValueError as error:
                results["broken model (labels shuffled)"] = {
                    "passed": False, "reason": f"training refused: {error}", "rules": [],
                }  # fmt: skip
                print(f"  broken model (labels shuffled): {error}")
    return {
        "simulated": True,
        "change_at": str(CHANGE_AT.date()),
        "trained_at": str(TRAIN_AT.date()),
        "results": results,
    }
