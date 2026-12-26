"""Compare the retraining strategies on the held-back stream."""

import copy
import json
import pickle
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from driftguard.config import Config
from driftguard.data.load import ORDER
from driftguard.evaluation.metrics import Costs, evaluate
from driftguard.experiment.strategies import (
    STRATEGIES,
    Outcome,
    Trained,
    Trainer,
    make_profile,
    pr_auc,
    run,
)
from driftguard.features.batch import build_features
from driftguard.features.core import FEATURES, CustomerState
from driftguard.lifecycle.retrain import fit_challenger, split_rows
from driftguard.lifecycle.rules import row_costs
from driftguard.models.fraud_model import XgboostScorer
from driftguard.simulation.changes import fraud_moves_online, prices_rise

REAL = "none (real stream)"
SUDDEN = "sudden (simulated)"
GRADUAL = "gradual (simulated)"
HARMLESS = "harmless (simulated)"
SCENARIOS = (REAL, SUDDEN, GRADUAL, HARMLESS)
FACTS = ("transaction_id", "customer_id", "event_time")


def changes(cfg: Config) -> dict[str, Callable[[pl.DataFrame, pl.Series], pl.DataFrame]]:
    plan = cfg.experiment
    return {
        SUDDEN: fraud_moves_online,
        GRADUAL: lambda rows, ids: fraud_moves_online(
            rows, ids, plan.change_at, plan.gradual_days, cfg.seed
        ),
        HARMLESS: prices_rise,
    }


def build_scenarios(transactions: pl.DataFrame, labels: pl.DataFrame, cfg: Config) -> None:
    """Features for the real stream and for each change, saved for reuse."""
    folder = _folder(cfg)
    if all((folder / f"{_short(s)}.parquet").exists() for s in SCENARIOS):
        return
    truth = labels.select("transaction_id", "is_fraud")
    fraud_ids = truth.filter("is_fraud")["transaction_id"]
    ordered = transactions.sort(ORDER)
    change = pl.col("event_time") >= cfg.experiment.change_at
    earliest = cfg.split.stream_start - timedelta(days=cfg.lifecycle.train_days)
    states: dict[int, CustomerState] = {}

    def ready(rows: pl.DataFrame, built: pl.DataFrame) -> pl.DataFrame:
        # float32 is what the model uses anyway; amounts stay exact because they are money.
        small = [pl.col(f).cast(pl.Float32) for f in FEATURES if f != "amount"]
        return (
            rows.select(FACTS)
            .join(built.with_columns(small), on="transaction_id", maintain_order="left")
            .join(truth, on="transaction_id", maintain_order="left", validate="1:1")
        )

    print("Building features up to the change...", flush=True)
    before = ordered.filter(~change)
    start = ready(before, build_features(before, states))
    start = start.filter(pl.col("event_time") >= earliest)
    after = ordered.filter(change)
    for name in SCENARIOS:
        print(f"Building features for: {name}", flush=True)
        rows = after if name == REAL else changes(cfg)[name](after, fraud_ids)
        built = ready(rows, build_features(rows, copy.deepcopy(states)))
        pl.concat([start, built]).write_parquet(folder / f"{_short(name)}.parquet")


def _folder(cfg: Config) -> Path:
    folder = cfg.processed_dir / "experiment"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _short(scenario: str) -> str:
    return scenario.split()[0]


def make_trainer(
    rows: pl.DataFrame, scenario: str, champion: XgboostScorer, cfg: Config
) -> Trainer:
    """Trains exactly as the live system does. Models are saved, so a run can be resumed."""

    def train(now: datetime) -> Trained | None:
        # Before the change every scenario is the real stream, so those models are shared.
        shared = now <= cfg.experiment.change_at
        name = _short(REAL if shared else scenario)
        path = _folder(cfg) / "models" / f"{name}-{cfg.training.seed}-{now:%Y%m%d}.pkl"
        if path.exists():
            return pickle.loads(path.read_bytes())
        oldest = now - timedelta(days=cfg.lifecycle.train_days)
        known = rows.filter(
            pl.col("event_time").is_between(oldest, now - cfg.label_delay, closed="left")
        )
        try:
            _, recent = split_rows(known, cfg)
        except ValueError:
            return None
        model = fit_challenger(known, champion, cfg)
        # Held-out customers: the model was not fitted on them, so this is a fair "normal".
        score = model.predict_proba(recent.select(model.scorer.features).to_numpy())[:, 1]
        fair = pr_auc(recent["is_fraud"].to_numpy(), score)
        trained = Trained(model, make_profile(recent, score), fair, now)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(pickle.dumps(trained))
        return trained

    return train


def phases(cfg: Config) -> dict[str, tuple[datetime, datetime]]:
    s, change = cfg.split, cfg.experiment.change_at
    return {
        "whole stream": (s.stream_start, s.stream_end),
        "before the change": (s.stream_start, change),
        "after the change": (change, s.stream_end),
    }


def summarise(stream: pl.DataFrame, out: Outcome, cfg: Config) -> dict:
    costs = Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier)
    y, amounts = stream["is_fraud"].to_numpy(), stream["amount"].to_numpy()
    each = row_costs(y, out.flag, amounts, costs)
    times = stream["event_time"].to_numpy()
    result: dict = {"phases": {}, "customer_costs": {}}
    for name, (start, end) in phases(cfg).items():
        part = (times >= np.datetime64(start)) & (times < np.datetime64(end))
        found = evaluate(y[part], out.score[part], amounts[part], np.inf, costs, cfg.max_fpr)
        flagged = out.flag[part]
        result["phases"][name] = {
            "frauds": found["frauds"],
            "pr_auc": found["pr_auc"],
            "recall_at_max_fpr": found["recall_at_max_fpr"],
            "predicted_to_actual": float(out.score[part].sum() / y[part].sum()),
            "total_cost": float(each[part].sum()),
            "cost_if_never_alerting": found["cost_if_never_alerting"],
            "alerts": int(flagged.sum()),
            "frauds_caught": int((flagged & y[part]).sum()),
            "replacements": sum(e["event"] == "replaced" for e in _in(out, start, end)),
            "trainings": sum(e["event"] == "trained" for e in _in(out, start, end)),
            "refusals": sum(e["event"] == "training refused" for e in _in(out, start, end)),
            "rejections": sum(e["event"] == "rejected" for e in _in(out, start, end)),
        }
        # Kept per customer, so that strategies can be compared by resampling customers.
        ids = stream["customer_id"].to_numpy()[part]
        result["customer_costs"][name] = np.bincount(
            ids, weights=each[part], minlength=int(stream["customer_id"].max()) + 1
        ).tolist()
    months = stream["event_time"].dt.truncate("1mo")
    result["monthly_cost"] = {
        str(m.date()): c
        for m, c in pl.DataFrame({"m": months, "c": each})
        .group_by("m").agg(pl.col("c").sum()).sort("m").iter_rows()
    }  # fmt: skip
    result["events"] = out.events
    return result


def _in(out: Outcome, start: datetime, end: datetime) -> list[dict]:
    return [e for e in out.events if start < e["at"] <= end]


def _run_file(scenario: str, seed: int, strategy: int, cfg: Config) -> Path:
    return _folder(cfg) / "runs" / f"{_short(scenario)}-{seed}-{strategy}.json"


def _finished(scenario: str, cfg: Config) -> bool:
    return all(
        _run_file(scenario, seed, i, cfg).exists()
        for seed in cfg.experiment.seeds
        for i in range(len(STRATEGIES))
    )


def run_all(champion: XgboostScorer, cfg: Config) -> dict:
    """Every scenario, seed and strategy. Finished runs are kept and not repeated."""
    results: dict = {}
    for scenario in SCENARIOS:
        if _finished(scenario, cfg):
            for index, strategy in enumerate(STRATEGIES):
                results.setdefault(scenario, {})[strategy] = [
                    json.loads(_run_file(scenario, seed, index, cfg).read_text(encoding="utf-8"))
                    for seed in cfg.experiment.seeds
                ]
            continue
        rows = pl.read_parquet(_folder(cfg) / f"{_short(scenario)}.parquet")
        stream = rows.filter(pl.col("event_time") >= cfg.split.stream_start)
        for seed in cfg.experiment.seeds:
            seeded = replace(cfg, training=replace(cfg.training, seed=seed))
            trainer = make_trainer(rows, scenario, champion, seeded)
            for strategy in STRATEGIES:
                path = _run_file(scenario, seed, STRATEGIES.index(strategy), cfg)
                if not path.exists():
                    result = summarise(stream, run(strategy, stream, trainer, seeded), cfg)
                    path.parent.mkdir(exist_ok=True)
                    path.write_text(json.dumps(result, default=str), encoding="utf-8")
                    late = result["phases"]["after the change"]
                    print(
                        f"{scenario:<22} seed {seed} {strategy:<17} PR-AUC after "
                        f"{late['pr_auc']:.3f}, cost {late['total_cost']:>9,.0f}, "
                        f"replaced {late['replacements']}",
                        flush=True,
                    )
                saved = json.loads(path.read_text(encoding="utf-8"))
                results.setdefault(scenario, {}).setdefault(strategy, []).append(saved)
    return results
