"""The strategy comparison, on generated rows with a stand-in model."""

from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from driftguard.config import load_config
from driftguard.experiment import strategies
from driftguard.experiment.runner import make_trainer
from driftguard.experiment.strategies import DRIFT, NEVER, RULES, SCHEDULE, Trained, run
from driftguard.features.core import FEATURES
from driftguard.models.fraud_model import XgboostScorer
from driftguard.simulation.changes import fraud_moves_online

START, END = datetime(2020, 1, 5), datetime(2020, 9, 6)
CHANGE = datetime(2020, 3, 1)


@pytest.fixture(scope="module")
def cfg():
    from pathlib import Path

    base = load_config(Path("configs/base.yaml"))
    split = replace(
        base.split,
        **dict(
            zip(
                vars(base.split),
                [datetime(2016, 1, 1), datetime(2016, 6, 1), datetime(2019, 6, 1), START, END],
                strict=True,
            )
        ),
    )
    training = replace(
        base.training, tune_start=datetime(2018, 1, 1), calibrate_start=datetime(2019, 1, 1)
    )
    return replace(base, split=split, training=training)


@pytest.fixture(scope="module")
def stream() -> pl.DataFrame:
    """60 days of quiet, then fraud changes from hour 1 to hour 2."""
    rng = np.random.default_rng(0)
    n = 80_000
    seconds = np.sort(rng.integers(int((END - START).total_seconds()), size=n))
    times = np.datetime64(START, "us") + seconds * np.timedelta64(1_000_000, "us")
    fraud = rng.random(n) < 0.02
    late = times >= np.datetime64(CHANGE)
    columns = {f: rng.random(n) for f in FEATURES}
    columns["amount"] = np.full(n, 100.0)
    columns["hour"] = np.where(fraud, np.where(late, 2.0, 1.0), 0.0)
    return pl.DataFrame(
        {
            "transaction_id": np.arange(n),
            "customer_id": rng.integers(300, size=n),
            "event_time": times,
            **columns,
            "is_fraud": fraud,
        }
    )


class Fixed:
    """Flags one value of `hour`."""

    threshold_ = 0.5

    def __init__(self, hour):
        self.hour = hour
        self.scorer = XgboostScorer(("hour",), {})

    def predict_proba(self, x):
        p = np.where(np.asarray(x)[:, 0] == self.hour, 0.97, 0.0001)
        return np.column_stack([1 - p, p])


def trainer(stream, hour_at, calls=None):
    def train(now):
        if calls is not None:
            calls.append(now)
        model, sample = Fixed(hour_at(now)), stream.head(5000)
        blank = Trained(model, {}, 1.0, now)
        return replace(blank, profile=strategies.make_profile(sample, blank.score(sample)))

    return train


def learns(now):
    """A good retraining: knows the new pattern once a week of labels has arrived."""
    return 2 if now > CHANGE + timedelta(days=14) else 1


def events(out, name):
    return [e["at"] for e in out.events if e["event"] == name]


def test_never_means_never(stream, cfg):
    calls = []
    out = run(NEVER, stream, trainer(stream, learns, calls), cfg)
    assert calls == [START]
    assert not events(out, "replaced")
    late = stream["event_time"].to_numpy() >= np.datetime64(CHANGE)
    assert not (out.flag & stream["is_fraud"].to_numpy())[late].any()


def test_the_schedule_ignores_results(stream, cfg):
    calls = []
    out = run(SCHEDULE, stream, trainer(stream, lambda _: 1, calls), cfg)
    assert calls == [START + timedelta(days=84 * i) for i in range(3)]
    assert events(out, "replaced") == calls[1:]


@pytest.mark.parametrize("strategy", [DRIFT, RULES])
def test_an_alert_leads_to_a_better_model(stream, cfg, strategy):
    out = run(strategy, stream, trainer(stream, learns), cfg)
    assert events(out, "replaced")
    assert min(events(out, "performance alert") + events(out, "drift alert")) > CHANGE
    last_month = stream["event_time"].to_numpy() >= np.datetime64(END - timedelta(days=30))
    np.testing.assert_array_equal(out.flag[last_month], stream["is_fraud"].to_numpy()[last_month])


def test_only_the_rules_stop_a_useless_replacement(stream, cfg):
    useless = trainer(stream, lambda now: 1 if now == START else 7)
    assert events(run(DRIFT, stream, useless, cfg), "replaced")
    out = run(RULES, stream, useless, cfg)
    assert not events(out, "replaced")
    assert events(out, "rejected")


def test_the_rules_wait_for_labels_before_replacing(stream, cfg):
    out = run(RULES, stream, trainer(stream, learns), cfg)
    trained, replaced = events(out, "trained"), events(out, "replaced")
    earliest = timedelta(days=cfg.lifecycle.test_min_days) + cfg.label_delay
    assert replaced[0] - max(t for t in trained if t < replaced[0]) >= earliest


@pytest.mark.parametrize("strategy", [SCHEDULE, DRIFT, RULES])
def test_changing_the_future_never_changes_the_past(stream, cfg, strategy):
    """Labels newer than the delay, and all later rows, must have no influence."""
    cut = CHANGE + timedelta(days=70)
    full = run(strategy, stream, trainer(stream, learns), cfg)
    unknown = pl.col("event_time") >= cut - cfg.label_delay
    altered = stream.with_columns(
        pl.when(unknown).then(~pl.col("is_fraud")).otherwise("is_fraud").alias("is_fraud")
    )
    other = run(strategy, altered, trainer(stream, learns), cfg)
    past = stream["event_time"].to_numpy() < np.datetime64(cut)
    np.testing.assert_array_equal(full.score[past], other.score[past])


def test_training_uses_only_known_labels(stream, cfg, monkeypatch, tmp_path):
    from driftguard.experiment import runner

    seen = []
    monkeypatch.setattr(runner, "split_rows", lambda rows, cfg: (rows, rows.head(3000)))
    monkeypatch.setattr(
        runner, "fit_challenger", lambda rows, *_: seen.append(rows["event_time"].max()) or Fixed(1)
    )
    now = CHANGE + timedelta(days=30)
    here = replace(cfg, processed_dir=tmp_path)
    make_trainer(stream, runner.REAL, XgboostScorer(("hour",), {}), here)(now)
    assert now - timedelta(days=8) < seen[0] < now - cfg.label_delay


def test_a_refused_training_keeps_the_model(stream, cfg):
    good = trainer(stream, learns)
    out = run(DRIFT, stream, lambda now: good(now) if now == START else None, cfg)
    assert events(out, "training refused")
    assert not events(out, "replaced")


def test_gradual_change_grows(prepared):
    transactions, labels = prepared
    ids = labels.filter("is_fraud")["transaction_id"]
    start = transactions["event_time"].min()
    moved = fraud_moves_online(transactions, ids, start, days=300, seed=1)
    changed = moved["channel"] != transactions["channel"]
    assert set(transactions.filter(changed)["transaction_id"]) <= set(ids)
    fraud = transactions.with_columns(changed=changed).filter(
        pl.col("transaction_id").is_in(ids.to_list()) & (pl.col("channel") != "Online Transaction")
    )
    half = fraud.height // 2
    assert fraud["changed"].head(half).mean() < fraud["changed"].tail(half).mean()
    sudden = fraud_moves_online(transactions, ids)
    assert (sudden.filter(pl.col("transaction_id").is_in(ids.to_list()))["city"] == "ONLINE").all()


def test_the_cost_comparison_and_the_generated_part_of_the_report(tmp_path):
    from driftguard.experiment import report

    def runs(cost):
        return [{"customer_costs": {"x": [cost + seed] * 50}} for seed in range(3)]

    found = report.compare(runs(1), runs(3), "x", seed=1)
    assert (found["change"], found["seeds_cheaper"]) == (-100, 3)
    assert found["low"] == found["high"] == -100  # every customer changed equally
    path = tmp_path / "report.md"
    path.write_text(f"written\n{report.START}\nold\n{report.END}\nalso written", encoding="utf-8")
    report.insert(path, "new")
    text = path.read_text(encoding="utf-8")
    assert "old" not in text
    assert text.startswith("written") and text.endswith("also written") and "new" in text
