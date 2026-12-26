"""Two studies about results that never arrive (all simulated on the held-back stream).

Blocked payments: a payment that was stopped never shows whether it was fraud. Each new model then
learns from what the old one let through. Letting a small random share of the risky payments pass
gives an honest sample, at a price.

Reviews: when people are the only source of results, which payments should they look at?

Every 12 weeks the model is trained again. The same rows, settings and seeds are used for every
way of working, so only the results it may learn from differ.
"""

import json
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from driftguard.config import Config
from driftguard.evaluation.metrics import Costs, recall_at_fpr
from driftguard.lifecycle.retrain import held_out, split_rows
from driftguard.lifecycle.rules import row_costs
from driftguard.models.fraud_model import FraudModel, XgboostScorer

ALL, LEFT_OUT, AS_FRAUD = "every result known", "blocked left out", "blocked counted as fraud"
PASS = {f"{share:.0%} let through": share for share in (0.01, 0.05, 0.2)}
BLOCKING = (ALL, LEFT_OUT, AS_FRAUD, *PASS)

NEVER, RANDOM, UNCERTAIN, RISKIEST = "no reviews", "random", "most uncertain", "riskiest"
REVIEWING = (NEVER, RANDOM, UNCERTAIN, RISKIEST, ALL)


KEPT = 0.25


def thin(rows: pl.DataFrame, seed: int) -> pl.DataFrame:
    """Keep every fraud and a quarter of the honest payments, each counting four times.

    Over 500 models are trained here, and this makes each one about three times faster.
    """
    kept = np.random.default_rng(seed).random(rows.height) < KEPT
    fraud = pl.col("is_fraud")
    return rows.filter(fraud | pl.Series(kept)).with_columns(
        weight=pl.when(fraud).then("weight").otherwise(pl.col("weight") / KEPT)
    )


def fit_weighted(rows: pl.DataFrame, champion: XgboostScorer, cfg: Config) -> FraudModel:
    """Like the live retraining, but a row can stand for several payments (`weight`)."""
    fit, recent = split_rows(rows, cfg)
    fit = thin(fit, cfg.training.seed)
    model = FraudModel(
        XgboostScorer(champion.features, {**champion.params, "random_state": cfg.training.seed})
    )
    model.fit(
        fit.select(champion.features).to_numpy(),
        fit["is_fraud"].to_numpy(),
        sample_weight=fit["weight"].to_numpy(),
    )
    return model.calibrate(
        recent.select(champion.features).to_numpy(),
        recent["is_fraud"].to_numpy(),
        recent["amount"].to_numpy(),
        Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier),
        recent["weight"].to_numpy(),
    )


def blocks(cfg: Config) -> list[tuple[datetime, datetime]]:
    start, step, found = cfg.split.stream_start, timedelta(cfg.experiment.schedule_days), []
    while start < cfg.split.stream_end:
        found.append((start, min(start + step, cfg.split.stream_end)))
        start += step
    return found


def probability(model: FraudModel, rows: pl.DataFrame) -> np.ndarray:
    return model.predict_proba(rows.select(model.scorer.features).to_numpy())[:, 1]


def learnable(
    rows: pl.DataFrame, flag: np.ndarray, way: str, rng: np.random.Generator
) -> tuple[pl.DataFrame, np.ndarray]:
    """What each way of working gets to learn, and which risky payments it let pass."""
    y = rows["is_fraud"].to_numpy()
    passed = flag & (rng.random(len(flag)) < PASS.get(way, 0))
    weight = np.ones(len(flag))
    if way in PASS:
        weight[passed] = 1 / PASS[way]
    if way == AS_FRAUD:
        y = y | flag
    seen = np.ones(len(flag), bool) if way in (ALL, AS_FRAUD) else ~flag | passed
    learned = rows.with_columns(is_fraud=pl.Series(y), weight=pl.Series(weight))
    return learned.filter(pl.Series(seen)), passed


def run_blocking(way: str, rows: pl.DataFrame, champion: XgboostScorer, cfg: Config) -> dict:
    costs = Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier)
    rng = np.random.default_rng(cfg.training.seed)
    start = cfg.split.stream_start
    known = rows.filter(pl.col("event_time") < start).with_columns(weight=pl.lit(1.0))
    model = fit_weighted(
        known.filter(pl.col("event_time") < start - cfg.label_delay), champion, cfg
    )
    result = {"total_cost": 0.0, "price_of_letting_through": 0.0, "refused_trainings": 0}
    each = []
    for start, end in blocks(cfg):
        now = rows.filter(pl.col("event_time").is_between(start, end, closed="left"))
        y, amounts = now["is_fraud"].to_numpy(), now["amount"].to_numpy()
        score = probability(model, now)
        flag = score >= model.threshold_
        learned, passed = learnable(now, flag, way, rng)
        cost = row_costs(y, flag & ~passed, amounts, costs).sum()
        result["total_cost"] += float(cost)
        result["price_of_letting_through"] += float(cost - row_costs(y, flag, amounts, costs).sum())
        each.append(
            {
                "start": f"{start:%Y-%m-%d}",
                "frauds": int(y.sum()),
                "pr_auc": float(average_precision_score(y, score)) if y.sum() >= 30 else None,
                "flagged": int(flag.sum()),
                "cost": float(cost),
            }
        )
        known = pl.concat([known, learned.select(known.columns)])
        oldest = end - timedelta(days=cfg.lifecycle.train_days)
        usable = known.filter(
            pl.col("event_time").is_between(oldest, end - cfg.label_delay, closed="left")
        )
        if end < cfg.split.stream_end:
            try:
                model = fit_weighted(usable, champion, cfg)
            except ValueError:  # too few known frauds: keep the old model, as the live system does
                result["refused_trainings"] += 1
    return {**result, "blocks": each}


def choose(score: np.ndarray, threshold: float, day: np.ndarray, way: str, count: int, rng):
    """Row numbers to review: the first `count` of each day in this order."""
    if way == RANDOM:
        order = rng.random(len(score))
    elif way == RISKIEST:
        order = -score
    else:  # closest to the point where the decision changes

        def odds(p):
            p = np.clip(p, 1e-9, 1 - 1e-9)
            return np.log(p / (1 - p))

        order = np.abs(odds(score) - odds(threshold))
    ranked = np.lexsort((order, day))
    _, first = np.unique(day[ranked], return_index=True)
    place = np.arange(len(ranked)) - np.repeat(first, np.diff(np.append(first, len(ranked))))
    return np.sort(ranked[place < count])


def run_reviews(
    way: str, rows: pl.DataFrame, champion: XgboostScorer, cfg: Config, per_day: int
) -> dict:
    """History is labelled. After that, only reviewed payments ever get a result."""
    rng, seed = np.random.default_rng(cfg.training.seed), cfg.training.seed
    costs = Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier)
    start, features = cfg.split.stream_start, champion.features
    rows = rows.with_columns(weight=pl.lit(1.0))
    known = rows.filter(pl.col("event_time") < start - cfg.label_delay)
    aside = held_out(known["customer_id"], cfg.lifecycle.holdout_customers, seed)
    # Reviewed payments are not a fair sample, so calibration always uses the labelled history.
    fair, reviewed = known.filter(aside), known.filter(~aside).head(0)

    history = thin(known.filter(~aside), seed)

    def fit() -> FraudModel:
        # Reviews are few and expensive, so only the free history is thinned out.
        learn = pl.concat([history, thin(reviewed, seed) if way == ALL else reviewed])
        model = FraudModel(XgboostScorer(features, {**champion.params, "random_state": seed}))
        model.fit(
            learn.select(features).to_numpy(),
            learn["is_fraud"].to_numpy(),
            sample_weight=learn["weight"].to_numpy(),
        )
        return model.calibrate(
            fair.select(features).to_numpy(), fair["is_fraud"].to_numpy(),
            fair["amount"].to_numpy(), costs,
        )  # fmt: skip

    model, each = fit(), []
    for start, end in blocks(cfg):
        now = rows.filter(pl.col("event_time").is_between(start, end, closed="left"))
        y, score = now["is_fraud"].to_numpy(), probability(model, now)
        day = now["event_time"].dt.date().to_physical().to_numpy()
        if way == NEVER:
            picked = np.empty(0, np.int64)
        elif way == ALL:
            picked = np.arange(len(y))
        else:
            picked = choose(score, model.threshold_, day, way, per_day, rng)
        each.append(
            {
                "start": f"{start:%Y-%m-%d}",
                "frauds": int(y.sum()),
                "pr_auc": float(average_precision_score(y, score)) if y.sum() >= 30 else None,
                "recall_at_max_fpr": recall_at_fpr(y, score, cfg.max_fpr) if y.any() else None,
                "reviewed": len(picked),
                "frauds_found": int(y[picked].sum()),
            }
        )
        if way != NEVER and end < cfg.split.stream_end:
            reviewed = pl.concat([reviewed, now[picked]])
            model = fit()
    return {"blocks": each}


def average(blocks: list[dict], key: str) -> float:
    """Over periods with enough frauds, each counting by its number of frauds."""
    usable = [b for b in blocks if b["frauds"] >= 30]
    return float(np.average([b[key] for b in usable], weights=[b["frauds"] for b in usable]))


def _spread(values: list[float]) -> dict:
    return {"mean": float(np.mean(values)), "min": min(values), "max": max(values)}


def run_study(name: str, champion: XgboostScorer, cfg: Config, per_day: int = 50) -> dict:
    """Every way of working with every seed. Finished runs are kept."""
    folder = cfg.processed_dir / "experiment"
    source = folder / "none.parquet"
    if not source.exists():
        raise FileNotFoundError("Stream features not found. Run `driftguard experiment` first.")
    rows = pl.read_parquet(source)
    ways: tuple[str, ...] = BLOCKING if name == "blocking" else REVIEWING
    run: Callable[..., dict] = run_blocking if name == "blocking" else run_reviews
    extra = {} if name == "blocking" else {"per_day": per_day}
    found = {}
    for way in ways:
        runs = []
        for seed in cfg.experiment.seeds:
            path: Path = folder / name / f"{ways.index(way)}-{seed}.json"
            if not path.exists():
                seeded = replace(cfg, training=replace(cfg.training, seed=seed))
                result = run(way, rows, champion, seeded, **extra)
                path.parent.mkdir(exist_ok=True)
                path.write_text(json.dumps(result), encoding="utf-8")
            runs.append(json.loads(path.read_text(encoding="utf-8")))
        facts = {"pr_auc": _spread([average(r["blocks"], "pr_auc") for r in runs])}
        if name == "blocking":
            for key in ("total_cost", "price_of_letting_through", "refused_trainings"):
                facts[key] = _spread([r[key] for r in runs])
        else:
            facts["recall_at_max_fpr"] = _spread(
                [average(r["blocks"], "recall_at_max_fpr") for r in runs]
            )
            for key in ("reviewed", "frauds_found"):
                facts[key] = _spread([sum(b[key] for b in r["blocks"]) for r in runs])
        found[way] = {**facts, "runs": runs}
        shown = {k: round(v["mean"], 3) for k, v in facts.items()}
        print(f"  {way:<26}{shown}", flush=True)
    return found
