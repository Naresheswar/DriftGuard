"""Tests that fail if information from the future reaches the past."""

from dataclasses import replace

import polars as pl
import pytest
from conftest import DELAY
from leakage import assert_past_only

from driftguard.data.split import PERIODS, period, with_known_labels
from driftguard.models.rule import amount_ratio


def test_periods_are_in_order_and_cover_every_row_once(prepared, split):
    parts = [period(prepared[0], split, name) for name in PERIODS]
    assert all(p.height for p in parts)
    for earlier, later in zip(parts, parts[1:], strict=False):
        assert earlier["event_time"].max() < later["event_time"].min()
    assert pl.concat(parts)["transaction_id"].equals(prepared[0]["transaction_id"])


def test_row_exactly_on_a_boundary_belongs_to_the_later_period(prepared, split):
    row = prepared[0].head(1).with_columns(event_time=pl.lit(split.valid_start))
    assert period(row, split, "train").height == 0
    assert period(row, split, "valid").height == 1


def test_split_dates_must_increase(split):
    with pytest.raises(ValueError, match="increasing"):
        replace(split, valid_start=split.train_start)


def test_training_only_sees_labels_that_had_arrived(prepared, split):
    train = period(prepared[0], split, "train")
    known = with_known_labels(train, prepared[1], as_of=split.valid_start)
    assert 0 < known.height < train.height
    assert known["event_time"].max() <= split.valid_start - DELAY
    arrived = train.filter(pl.col("event_time") <= split.valid_start - DELAY)
    assert known["transaction_id"].equals(arrived["transaction_id"])


def test_rule_uses_only_the_past(prepared):
    assert_past_only(lambda df: amount_ratio(df, min_history=3), prepared[0])


def test_checker_catches_a_leaky_rule(prepared):
    """If this fails, the leakage check itself is broken."""

    def leaky(df: pl.DataFrame) -> pl.DataFrame:
        average = pl.col("amount").mean().over("customer_id")  # includes future purchases
        return df.select("transaction_id", score=pl.col("amount") / average)

    with pytest.raises(AssertionError):
        assert_past_only(leaky, prepared[0])


def test_rule_excludes_the_current_amount_from_its_own_average(prepared):
    history = prepared[0].filter(pl.col("customer_id") == 0).head(5)
    rows = history.with_columns(amount=pl.Series([10.0, 20.0, -50.0, 30.0, 100.0]))
    # Past purchases before the last row: 10, 20, 30. The refund is ignored.
    scores = amount_ratio(rows, min_history=3)["score"].to_list()
    assert scores == [1.0, 1.0, 0.0, 1.0, 5.0]


def test_input_order_does_not_change_the_rule(prepared):
    normal = amount_ratio(prepared[0], 3)
    shuffled = amount_ratio(prepared[0].sample(fraction=1, shuffle=True, seed=0), 3)
    assert normal.equals(shuffled)
