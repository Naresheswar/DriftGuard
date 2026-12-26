"""Blocked payments, review order and the simulated evasive fraudster."""

from datetime import datetime

import numpy as np
import polars as pl
import pytest

from driftguard.evaluation.metrics import Costs, choose_threshold
from driftguard.experiment import hidden_labels as study
from driftguard.features.batch import build_features
from driftguard.features.core import FEATURES
from driftguard.simulation import evasion


@pytest.fixture
def week():
    rng = np.random.default_rng(0)
    fraud = rng.random(20_000) < 0.3
    rows = pl.DataFrame({"is_fraud": fraud, "n": np.arange(20_000)})
    return rows, rng.random(20_000) < 0.5, fraud


def test_blocked_results_stay_hidden(week):
    rows, flag, _ = week
    learned, passed = study.learnable(rows, flag, study.LEFT_OUT, np.random.default_rng(1))
    assert not passed.any()
    assert learned["n"].to_list() == np.flatnonzero(~flag).tolist()


def test_counting_blocked_as_fraud_changes_only_blocked_payments(week):
    rows, flag, fraud = week
    learned, _ = study.learnable(rows, flag, study.AS_FRAUD, np.random.default_rng(1))
    np.testing.assert_array_equal(learned["is_fraud"].to_numpy(), fraud | flag)


def test_letting_some_through_gives_an_honest_picture(week):
    """Weighted by how many payments each one stands for, the sample matches the truth."""
    rows, flag, fraud = week
    learned, passed = study.learnable(rows, flag, "5% let through", np.random.default_rng(1))
    assert passed.sum() == pytest.approx(0.05 * flag.sum(), rel=0.2)
    assert not (passed & ~flag).any()
    weight = learned["weight"].to_numpy()
    assert weight.sum() == pytest.approx(len(flag), rel=0.1)
    assert (weight * learned["is_fraud"].to_numpy()).sum() == pytest.approx(fraud.sum(), rel=0.15)


def test_threshold_weights_act_like_repeated_rows():
    rng = np.random.default_rng(3)
    y, score = rng.random(200) < 0.3, rng.random(200).round(2)
    score = np.where(y, score**0.5, score)
    amounts, weight = rng.uniform(1, 30, 200), rng.integers(1, 5, 200)
    again = np.repeat(np.arange(200), weight)
    expected = choose_threshold(y[again], score[again], amounts[again], Costs(5, 1))
    assert choose_threshold(y, score, amounts, Costs(5, 1), weight) == expected


@pytest.mark.parametrize(
    ("way", "expected"), [(study.RISKIEST, [0, 1, 5, 6]), (study.UNCERTAIN, [1, 2, 6, 7])]
)
def test_reviews_follow_the_order_within_each_day(way, expected):
    score = np.array([0.9, 0.3, 0.2, 0.01, 0.001] * 2)
    day = np.repeat([1, 2], 5)
    assert study.choose(score, 0.25, day, way, 2, None).tolist() == expected


def test_random_reviews_use_the_same_number(week):
    rng = np.random.default_rng(0)
    day = np.sort(rng.integers(0, 10, 1000))
    picked = study.choose(rng.random(1000), 0.5, day, study.RANDOM, 7, rng)
    assert np.bincount(day[picked]).tolist() == [7] * 10


def test_attempts_use_the_real_history_and_leave_the_original_alone(prepared):
    transactions, labels = prepared
    frauds = set(labels.filter("is_fraud")["transaction_id"].to_list())
    attempts = evasion.make_attempts(transactions, frauds, seed=0)
    assert attempts["transaction_id"].n_unique() == len(frauds)
    original = attempts.filter(pl.col("attempt") == "as it was").sort("transaction_id")
    expected = build_features(transactions).filter(pl.col("transaction_id").is_in(list(frauds)))
    np.testing.assert_array_equal(
        original.select(FEATURES).to_numpy(),
        expected.sort("transaction_id").select(FEATURES).to_numpy(),
    )
    half = attempts.filter(pl.col("attempt") == "amount -50%").sort("transaction_id")
    np.testing.assert_allclose(half["amount"], original["amount"] / 2, atol=0.006)
    later = attempts.filter(pl.col("attempt") == "2 h later").sort("transaction_id")
    np.testing.assert_allclose(later["minutes_since_last"], original["minutes_since_last"] + 120)
    known = attempts.filter(pl.col("attempt") == "a merchant the customer knows")
    assert known["is_new_merchant"].mean() < original["is_new_merchant"].mean() or (
        original["is_new_merchant"].sum() == 0
    )


def test_more_tries_never_help_the_defender(prepared, loaded):
    transactions, labels = prepared
    frauds = set(labels.filter("is_fraud")["transaction_id"].to_list())
    found = evasion.measure(loaded.model, evasion.make_attempts(transactions, frauds, seed=0))
    shares = [found["changes"][f"up to {n} random mixtures"]["got_through"] for n in (1, 3, 10)]
    assert found["caught_unchanged"] > 0
    assert shares == sorted(shares)
    assert all(0 <= s <= 1 for s in shares)


def test_block_dates_cover_the_stream(cfg):
    found = study.blocks(cfg)
    assert found[0][0] == cfg.split.stream_start
    assert found[-1][1] == cfg.split.stream_end
    assert all(a[1] == b[0] for a, b in zip(found, found[1:], strict=False))
    assert isinstance(found[0][0], datetime)


def test_thinning_keeps_every_fraud_and_the_honest_total(week):
    rows = week[0].with_columns(weight=pl.lit(2.0))
    thinned = study.thin(rows, seed=1)
    assert thinned["is_fraud"].sum() == rows["is_fraud"].sum()
    honest = thinned.filter(~pl.col("is_fraud"))["weight"].sum()
    assert honest == pytest.approx(2 * (~rows["is_fraud"]).sum(), rel=0.05)
