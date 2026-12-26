"""Prove the features are correct, use only the past, and match live scoring."""

import math
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from leakage import assert_past_only
from polars.testing import assert_frame_equal

from driftguard.features.batch import build_features
from driftguard.features.core import (
    FEATURES,
    MIN_HISTORY,
    CustomerState,
    Transaction,
    compute,
    update,
)
from driftguard.models.rule import amount_ratio

NOON = datetime(2020, 5, 4, 12, 0)


def tx(minutes=0, amount=10.0, merchant=1, city="Boston", channel="Chip Transaction"):
    when = NOON + timedelta(minutes=minutes)
    return Transaction(7, when, amount, merchant, 5411, city, "MA", channel)


def features_after(history, current) -> dict:
    state = CustomerState()
    for item in history:
        compute(state, item)
        update(state, item)
    return dict(zip(FEATURES, compute(state, current), strict=True))


def test_training_and_live_features_match_exactly(prepared):
    """Live path: one event at a time, with state saved to JSON and reloaded, as in Redis."""
    transactions = prepared[0]
    store: dict[int, str] = {}
    live = []
    for row in transactions.iter_rows(named=True):
        event = Transaction(**{name: row[name] for name in Transaction._fields})
        saved = store.get(event.customer_id)
        state = CustomerState.from_json(saved) if saved else CustomerState()
        live.append((row["transaction_id"], *map(float, compute(state, event))))
        update(state, event)
        store[event.customer_id] = state.to_json()
    expected = pl.DataFrame(live, schema=["transaction_id", *FEATURES], orient="row")
    assert_frame_equal(build_features(transactions), expected, check_exact=True)


def test_every_feature_uses_only_the_past(prepared):
    assert_past_only(build_features, prepared[0])


def test_history_features_match_a_separate_slow_calculation(prepared):
    """Matching paths could share one bug, so recompute straight from the definitions."""
    rows = prepared[0].head(1500).to_dicts()
    built = build_features(prepared[0].head(1500)).to_dicts()
    for i, (now, got) in enumerate(zip(rows, built, strict=True)):
        past = [r for r in rows[:i] if r["customer_id"] == now["customer_id"]]
        hour = [r for r in past if now["event_time"] - r["event_time"] < timedelta(hours=1)]
        assert got["tx_last_hour"] == len(hour)
        assert got["spend_last_hour"] == pytest.approx(sum(max(r["amount"], 0) for r in hour))
        bought = [r["amount"] for r in past if r["amount"] > 0]
        if len(bought) >= MIN_HISTORY:
            assert got["amount_vs_usual"] == pytest.approx(
                now["amount"] / (sum(bought) / len(bought))
            )
        else:
            assert math.isnan(got["amount_vs_usual"])
        if past:
            gap = now["event_time"] - past[-1]["event_time"]
            assert got["minutes_since_last"] == gap.total_seconds() / 60
            assert got["is_new_merchant"] == all(
                r["merchant_id"] != now["merchant_id"] for r in past
            )


def test_agrees_with_the_phase_1_rule(prepared):
    ratio = build_features(prepared[0])["amount_vs_usual"].fill_nan(1.0).clip(0)
    rule = amount_ratio(prepared[0], MIN_HISTORY)
    purchase = prepared[0]["amount"] > 0
    assert (ratio.filter(purchase) - rule["score"].filter(purchase)).abs().max() < 1e-9


def test_last_hour_excludes_events_exactly_one_hour_old():
    got = features_after([tx(0, 5), tx(1, 7), tx(30, -20)], tx(60))
    assert (got["tx_last_hour"], got["spend_last_hour"]) == (2, 7)
    assert got["minutes_since_last"] == 30


def test_new_merchant_and_location():
    history = [tx(0, merchant=1, city="Boston")]
    assert features_after(history, tx(5, merchant=1))["is_new_merchant"] == 0
    away = features_after(history, tx(5, merchant=2, city="Rome"))
    assert (away["is_new_merchant"], away["is_new_location"]) == (1, 1)
    online = features_after(history, tx(5, city="ONLINE", channel="Online Transaction"))
    assert online["is_new_location"] == 0


def test_first_transaction_has_unknown_history():
    got = features_after([], tx())
    for name in ("amount_vs_usual", "minutes_since_last", "is_new_merchant", "is_new_location"):
        assert math.isnan(got[name])
    assert got["tx_last_hour"] == 0


def test_computing_does_not_change_the_state():
    state = CustomerState()
    update(state, tx())
    before = state.to_json()
    compute(state, tx(5, merchant=99))
    assert state.to_json() == before


def test_out_of_order_events_are_refused():
    with pytest.raises(ValueError, match="time order"):
        features_after([tx(10)], tx(5))


def test_comparison_separates_rounding_from_real_differences():
    from driftguard.features.compare import compare

    base = np.ones((4, len(FEATURES)))
    base[3, 2] = np.nan
    other = base.copy()
    other[1, 2] += 1e-14
    other[2, 0] += 1e-6
    result = compare(other, base)
    assert result["rows_with_different_features"] == 1
    assert result["rows_with_only_rounding_differences"] == 1
    assert result["by_feature"] == {FEATURES[0]: 1}
    other[3, 2] = 0  # missing on one side only
    assert compare(other, base)["rows_with_different_features"] == 2
