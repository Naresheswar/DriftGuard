"""Replay the stream week by week under one retraining strategy.

The same checks, limits and rules as the live system, on arrays instead of PostgreSQL, so
that three years can be repeated for many strategies, changes and seeds.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from driftguard.config import Config
from driftguard.evaluation.metrics import Costs
from driftguard.features.core import FEATURES
from driftguard.lifecycle.rules import Paired, judge, test_period
from driftguard.models.fraud_model import FraudModel
from driftguard.monitoring.drift import build_profile, check_drift
from driftguard.monitoring.performance import check_performance

NEVER, SCHEDULE, DRIFT, RULES = STRATEGIES = (
    "never retrain",
    "on schedule",
    "on alert",
    "on alert + rules",
)


@dataclass(frozen=True)
class Trained:
    """A model and what was normal when it was made, for the drift and performance checks."""

    model: FraudModel
    profile: dict
    pr_auc: float
    trained_at: datetime

    def score(self, rows: pl.DataFrame) -> np.ndarray:
        x = rows.select(self.model.scorer.features).to_numpy()
        return self.model.predict_proba(x)[:, 1]


# Given a moment, train on what was known then. None means training was refused.
Trainer = Callable[[datetime], Trained | None]


@dataclass
class Outcome:
    score: np.ndarray
    flag: np.ndarray
    events: list[dict] = field(default_factory=list)


def columns_for_drift(rows: pl.DataFrame, score: np.ndarray) -> dict[str, np.ndarray]:
    return {name: rows[name].to_numpy() for name in FEATURES} | {"score": score}


def speed_ms(model: FraudModel, rows: pl.DataFrame) -> float:
    one, times = rows.select(model.scorer.features).head(1).to_numpy(), []
    for _ in range(100):
        started = time.perf_counter()
        model.predict_proba(one)
        times.append((time.perf_counter() - started) * 1000)
    return float(np.percentile(times, 95))


def run(strategy: str, stream: pl.DataFrame, train: Trainer, cfg: Config) -> Outcome:
    """`stream` holds sorted rows with features and labels. A label is read only once known."""
    start, delay, limits = cfg.split.stream_start, cfg.label_delay, cfg.lifecycle
    week = timedelta(days=cfg.monitoring.drift_window_days)
    period = timedelta(days=cfg.monitoring.performance_window_days)
    costs = Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier)
    times = stream["event_time"].to_numpy()
    y, amounts = stream["is_fraud"].to_numpy(), stream["amount"].to_numpy()
    customers = stream["customer_id"].to_numpy()

    def between(a: datetime, b: datetime) -> slice:
        i, j = np.searchsorted(times, [np.datetime64(a, "us"), np.datetime64(b, "us")])
        return slice(int(i), int(j))

    out = Outcome(np.zeros(len(y)), np.zeros(len(y), dtype=bool))
    champion = train(start)
    if champion is None:
        raise ValueError("The first model could not be trained")
    served_by = np.zeros(len(y), dtype=np.int16)
    number, last_training, checked = 0, start, start
    challenger: Trained | None = None
    test_start, silent = start, np.zeros(len(y))
    alerts: list[tuple[datetime, int]] = []  # end of the period, and the model it is about

    def note(event: str, now: datetime, **facts) -> None:
        out.events.append({"event": event, "at": now, **facts})

    def replace(new: Trained, now: datetime) -> None:
        nonlocal champion, number
        champion, number = new, number + 1
        note("replaced", now)

    begin = start
    while begin < cfg.split.stream_end:
        now = min(begin + week, cfg.split.stream_end)
        rows = between(begin, now)
        chunk = stream[rows]
        out.score[rows] = champion.score(chunk)
        out.flag[rows] = out.score[rows] >= champion.model.threshold_
        served_by[rows] = number
        if challenger:
            silent[rows] = challenger.score(chunk)

        # Checks that need no labels.
        if now - begin == week:
            found = check_drift(
                champion.profile, columns_for_drift(chunk, out.score[rows]),
                cfg.monitoring.psi_warning, cfg.monitoring.psi_alert, cfg.monitoring.min_rows,
            )  # fmt: skip
            drifted = [r["feature"] for r in found if r["status"] == "alert"]
            if drifted:
                alerts.append((now, number))
                note("drift alert", now, features=drifted)
        # Checks on periods whose labels have all arrived.
        while checked + period <= now - delay:
            window = between(checked, checked + period)
            checked += period
            mine = served_by[window] == number
            if mine.any():
                result = check_performance(
                    y[window][mine], out.score[window][mine], out.flag[window][mine],
                    amounts[window][mine], champion.pr_auc, costs, cfg.max_fpr, cfg.monitoring,
                )  # fmt: skip
                if result["status"] == "alert":
                    alerts.append((checked, number))
                    note("performance alert", now, pr_auc=result["pr_auc"])

        if challenger:
            days = (now - delay - test_start).days
            days = min(days, limits.test_max_days)
            if days >= limits.test_min_days:
                known = between(test_start, test_start + timedelta(days=days))
                since = (times[known] - np.datetime64(test_start, "us")).astype("timedelta64[D]")
                frauds = np.bincount(since.astype(int)[y[known]], minlength=days)
                length = test_period(frauds.tolist(), limits)
                if length:
                    used = between(test_start, test_start + timedelta(days=length))
                    new_flag = silent[used] >= challenger.model.threshold_
                    pairs = Paired(
                        y[used], amounts[used], customers[used],
                        silent[used], new_flag, out.score[used], out.flag[used],
                    )  # fmt: skip
                    speed = speed_ms(challenger.model, chunk)
                    result = judge(pairs, 1.0, speed, costs, limits, cfg.seed)
                    if result["passed"]:
                        # As in the live system, the test period becomes the new normal.
                        test_rows = stream[used]
                        profile = make_profile(test_rows, silent[used])
                        new_auc = pr_auc(y[used], silent[used])
                        replace(
                            Trained(challenger.model, profile, new_auc, challenger.trained_at), now
                        )
                    else:
                        failed = [r["rule"] for r in result["rules"] if not r["passed"]]
                        note("rejected", now, failed=failed)
                    challenger = None
                elif days == limits.test_max_days:
                    note("rejected", now, failed=["enough frauds"])
                    challenger = None
        elif now < cfg.split.stream_end and _due(strategy, now, last_training, alerts, number, cfg):
            new = train(now)
            note("trained" if new else "training refused", now)  # a refusal is tried again
            last_training = now if new else last_training
            if new and strategy == RULES:
                challenger, test_start = new, now
            elif new:
                replace(new, now)
        begin = now
    return out


def _due(
    strategy: str,
    now: datetime,
    last_training: datetime,
    alerts: list[tuple[datetime, int]],
    champion: int,
    cfg: Config,
) -> bool:
    if strategy == NEVER:
        return False
    if strategy == SCHEDULE:
        return now - last_training >= timedelta(days=cfg.experiment.schedule_days)
    trained_before = last_training > cfg.split.stream_start
    wait = timedelta(days=cfg.lifecycle.min_days_between_training)
    if trained_before and now < last_training + wait:
        return False
    return any(end > last_training and about == champion for end, about in alerts)


def make_profile(rows: pl.DataFrame, score: np.ndarray) -> dict:
    return build_profile(columns_for_drift(rows, score))


def pr_auc(y: np.ndarray, score: np.ndarray) -> float:
    return float(average_precision_score(y, score))
