from datetime import timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from driftguard.data.load import ORDER
from driftguard.features.core import FEATURES
from driftguard.graph.features import GRAPH, RISK, SMOOTHING, build_graph_features
from driftguard.graph.neighbours import find_neighbours

DELAY = timedelta(days=7)


@pytest.fixture(scope="module")
def data(prepared):
    """Fewer merchants than the shared fixture, so that customers really meet."""
    transactions, labels = prepared
    transactions = transactions.with_columns(pl.col("merchant_id") % 40).sort(ORDER)
    return transactions, labels.sort("transaction_id")


def test_values_match_a_slow_and_simple_calculation(data):
    """Written directly from the definitions, looking at the whole past each time."""
    transactions, labels = data
    built = build_graph_features(transactions, labels)
    known = transactions.join(labels.select("transaction_id", "is_fraud"), on="transaction_id")
    known = known.sort(ORDER).with_row_index("n")
    for n in np.random.default_rng(0).choice(known.height, 60, replace=False):
        me = known.row(int(n), named=True)
        now = me["event_time"]
        past = known.filter(pl.col("n") < n)
        there = past.filter(pl.col("merchant_id") == me["merchant_id"])
        first = there.group_by("customer_id").agg(pl.col("n").min())["n"].to_list()
        today = there.filter(pl.col("event_time") > now - timedelta(days=1))
        told = known.filter(pl.col("event_time") <= now - DELAY)
        told_there = told.filter(pl.col("merchant_id") == me["merchant_id"])
        month = told.filter(pl.col("is_fraud") & (pl.col("event_time") > now - timedelta(days=30)))
        average = told["is_fraud"].mean() or 0.0
        others = set(there.tail(50)["customer_id"]) - {me["customer_id"]}
        expected = {
            "merchant_payments": there.height,
            "merchant_customers": there["customer_id"].n_unique(),
            "merchant_tx_last_day": today.height,
            "merchant_new_share": np.isin(today["n"], first).mean() if today.height else 0.0,
            "merchant_fraud_rate": (told_there["is_fraud"].sum() + SMOOTHING * average)
            / (told_there.height + SMOOTHING),
            "merchant_frauds_month": (month["merchant_id"] == me["merchant_id"]).sum(),
            "customer_frauds_month": (month["customer_id"] == me["customer_id"]).sum(),
            "neighbour_risk": len(others & set(month["customer_id"])) / len(others)
            if others
            else 0.0,
        }
        found = built.row(int(n), named=True)
        assert found["transaction_id"] == me["transaction_id"]
        for name in GRAPH:
            assert found[name] == pytest.approx(expected[name], rel=1e-5), name


def test_later_payments_and_results_not_yet_arrived_change_nothing(data):
    transactions, labels = data
    cut = transactions["event_time"][transactions.height // 2]
    before = build_graph_features(transactions, labels)
    changed = transactions.with_columns(
        merchant_id=pl.when(pl.col("event_time") > cut).then(1).otherwise("merchant_id")
    )
    flipped = labels.with_columns(
        is_fraud=pl.when(pl.col("available_at") > cut)
        .then(~pl.col("is_fraud"))
        .otherwise("is_fraud")
    )
    after = build_graph_features(changed, flipped)
    rows = (transactions["event_time"] <= cut).to_numpy()
    assert_frame_equal(before.filter(rows), after.filter(rows))
    assert not before.filter(~rows).equals(after.filter(~rows))


def test_results_do_reach_the_risk_features(data):
    transactions, labels = data
    before = build_graph_features(transactions, labels)
    after = build_graph_features(transactions, labels.with_columns(~pl.col("is_fraud")))
    for name in GRAPH:
        assert before[name].equals(after[name]) == (name not in RISK), name


def test_links_point_only_to_earlier_payments_and_known_results(data):
    transactions, _ = data
    links = find_neighbours(transactions, DELAY, 4)
    rows = transactions.with_row_index("n")
    for n in np.random.default_rng(1).choice(rows.height, 60, replace=False):
        me, past = rows.row(int(n), named=True), rows.filter(pl.col("n") < n)
        there = past.filter(pl.col("merchant_id") == me["merchant_id"])
        expected = {
            "customer": past.filter(pl.col("customer_id") == me["customer_id"]),
            "merchant": there,
            "merchant_known": there.filter(pl.col("event_time") <= me["event_time"] - DELAY),
        }
        for name, found in links.items():
            latest = expected[name]["n"].to_list()[::-1][:4]
            assert found[n].tolist() == latest + [-1] * (4 - len(latest)), name


def test_links_need_time_order(data):
    with pytest.raises(ValueError, match="time order"):
        find_neighbours(data[0].reverse(), DELAY, 4)


@pytest.fixture(scope="module")
def payments(data):
    """A maker of small graphs, so that a test can change something and build it again."""
    pytest.importorskip("torch_geometric")
    from driftguard.features.batch import build_features
    from driftguard.graph.network import make_graph

    transactions, labels = data
    x = build_features(transactions).select(FEATURES).to_numpy()
    fraud = transactions.join(labels, on="transaction_id", maintain_order="left")["is_fraud"]
    seconds = transactions["event_time"].dt.epoch("s").to_numpy()
    links = find_neighbours(transactions, DELAY, 4)
    fit = np.arange(len(x)) < 3000
    truth = fraud.to_numpy()

    def make(x=x, fraud=truth):
        customer = transactions["customer_id"].to_numpy()
        delay = int(DELAY.total_seconds())
        return make_graph(x, seconds, customer, fraud, links, delay, fit, "cpu")

    return make, x, truth, seconds


def test_network_cannot_see_the_future_or_results_not_yet_arrived(payments):
    from driftguard.graph.network import PaymentNetwork, scores

    make, x, fraud, seconds = payments
    network = PaymentNetwork(make(), width=16, heads=2).eval()
    n, everything = 4000, np.arange(len(x))
    rows = everything[:n]
    before = scores(network, make(), rows)

    later = x.copy()
    later[n:, 0] += 1000
    np.testing.assert_array_equal(scores(network, make(x=later), rows), before)

    # Only results that arrive after row n's moment are flipped, the row's own result included.
    unknown = seconds > seconds[n - 1] - DELAY.total_seconds()
    hidden = scores(network, make(fraud=fraud ^ unknown), rows[-1:])
    np.testing.assert_array_equal(hidden, scores(network, make(), rows[-1:]))
    # The test would be worthless if results never mattered.
    assert not np.allclose(scores(network, make(fraud=~fraud), rows), before)


def test_network_without_links_uses_only_the_payment(payments):
    from driftguard.graph.network import PaymentNetwork, scores

    make, x, fraud, _ = payments
    network = PaymentNetwork(make(), links=(), width=16).eval()
    changed = x.copy()
    changed[3000:4000, 0] += 1000  # rows 0 to 2999 set the scaling, so they stay
    rows = np.arange(4000, 4100)
    after = scores(network, make(x=changed, fraud=~fraud), rows)
    np.testing.assert_array_equal(scores(network, make(), rows), after)


def test_network_training_learns_and_repeats(payments):
    from sklearn.metrics import average_precision_score

    from driftguard.graph.network import scores, train

    make, _, fraud, _ = payments
    graph, rows = make(), np.arange(3000)
    settings = {
        "width": 16,
        "dropout": 0.0,
        "learning_rate": 0.01,
        "weight_decay": 0.0,
        "fraud_weight": 1.0,
        "honest_rows": 1000,
    }
    first, second = (
        scores(train(graph, rows, settings, seed=1, epochs=40), graph, rows) for _ in range(2)
    )
    np.testing.assert_allclose(first, second, rtol=1e-5)
    assert average_precision_score(fraud[:3000], first) > 3 * fraud[:3000].mean()
