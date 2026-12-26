"""What the network of customers and merchants says about a payment.

Every payment links one customer to one merchant. These features describe the merchant's side and
the people around it, which the 13 customer features cannot see.

Two rules prevent leakage: only earlier payments count, and a true result counts only from the
moment it arrived (7 days after its payment).
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from driftguard.data.load import ORDER

STRUCTURE = (
    "merchant_payments",  # so far
    "merchant_customers",  # different customers so far
    "merchant_tx_last_day",
    "merchant_new_share",  # share of the last day's payments by first-time customers
)
RISK = (
    "merchant_fraud_rate",  # among known results, pulled towards the average when there are few
    "merchant_frauds_month",  # known frauds in the last 30 days
    "customer_frauds_month",
    "neighbour_risk",  # share of the merchant's last customers who had fraud somewhere this month
)
GRAPH = STRUCTURE + RISK

DAY, MONTH = 86_400, 30 * 86_400
SMOOTHING = 100  # the same as in the Phase 1 shortcut check
NEIGHBOURS = 50


@dataclass(slots=True)
class Merchant:
    payments: int = 0
    customers: set[int] = field(default_factory=set)
    last_day: deque = field(default_factory=deque)  # (time, was a new customer)
    recent: deque = field(default_factory=lambda: deque(maxlen=NEIGHBOURS))
    known: int = 0
    known_frauds: int = 0
    fraud_times: deque = field(default_factory=deque)


class Network:
    def __init__(self) -> None:
        self.merchants: dict[int, Merchant] = {}
        self.customer_frauds: dict[int, deque] = {}
        self.known = self.known_frauds = 0

    def learn(self, customer: int, merchant: int, paid_at: int, fraud: bool) -> None:
        """A true result arrived."""
        place = self.merchants[merchant]
        place.known += 1
        self.known += 1
        if fraud:
            place.known_frauds += 1
            self.known_frauds += 1
            place.fraud_times.append(paid_at)
            self.customer_frauds.setdefault(customer, deque()).append(paid_at)

    def _frauds_this_month(self, times: deque | None, now: int) -> int:
        while times and times[0] <= now - MONTH:
            times.popleft()
        return len(times) if times else 0

    def compute(self, customer: int, merchant: int, now: int) -> tuple[float, ...]:
        """Features in GRAPH order. Reads the past only."""
        average = self.known_frauds / self.known if self.known else 0.0
        mine = self._frauds_this_month(self.customer_frauds.get(customer), now)
        place = self.merchants.get(merchant)
        if place is None:
            return (0, 0, 0, 0.0, average, 0, mine, 0.0)
        while place.last_day and place.last_day[0][0] <= now - DAY:
            place.last_day.popleft()
        today = len(place.last_day)
        others = set(place.recent) - {customer}
        risky = sum(
            self._frauds_this_month(self.customer_frauds.get(other), now) > 0 for other in others
        )
        return (
            place.payments,
            len(place.customers),
            today,
            sum(new for _, new in place.last_day) / today if today else 0.0,
            (place.known_frauds + SMOOTHING * average) / (place.known + SMOOTHING),
            self._frauds_this_month(place.fraud_times, now),
            mine,
            risky / len(others) if others else 0.0,
        )

    def update(self, customer: int, merchant: int, now: int) -> None:
        place = self.merchants.setdefault(merchant, Merchant())
        place.last_day.append((now, customer not in place.customers))
        place.payments += 1
        place.customers.add(customer)
        place.recent.append(customer)


def _seconds(moment: pl.Expr) -> pl.Expr:
    return moment.dt.epoch("s")


def build_graph_features(transactions: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    """One row per transaction in time order, walking through payments and arriving results."""
    ordered = transactions.sort(ORDER)
    payments = ordered.select("customer_id", "merchant_id", _seconds(pl.col("event_time")))
    results = (
        ordered.select("transaction_id", "customer_id", "merchant_id", "event_time")
        .join(labels.select("transaction_id", "is_fraud", "available_at"), on="transaction_id")
        .sort("available_at", "transaction_id")
        .select(
            _seconds(pl.col("available_at")),
            "customer_id",
            "merchant_id",
            _seconds(pl.col("event_time")).alias("paid_at"),
            "is_fraud",
        )
    )
    network = Network()
    values = np.empty((ordered.height, len(GRAPH)), np.float32)
    arrivals = results.iter_rows()
    upcoming = next(arrivals, None)
    for i, (customer, merchant, now) in enumerate(payments.iter_rows()):
        while upcoming is not None and upcoming[0] <= now:
            network.learn(*upcoming[1:])
            upcoming = next(arrivals, None)
        values[i] = network.compute(customer, merchant, now)
        network.update(customer, merchant, now)
    return pl.DataFrame(values, schema=list(GRAPH), orient="row").insert_column(
        0, ordered["transaction_id"]
    )
