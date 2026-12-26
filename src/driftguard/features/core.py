"""The only place features are calculated, for both training and live scoring.

For each transaction: call `compute` first, then `update`. That order is what stops a
transaction from counting towards its own history.
"""

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import NamedTuple

FEATURES = (
    "amount",
    "amount_vs_usual",
    "amount_z",
    "tx_last_hour",
    "spend_last_hour",
    "minutes_since_last",
    "is_new_merchant",
    "is_new_location",
    "is_online",
    "is_chip",
    "hour",
    "weekday",
    "mcc",
)

MIN_HISTORY = 5  # purchases needed before "usual spending" means anything
HOUR = 3600
NAN = math.nan


class Transaction(NamedTuple):
    customer_id: int
    event_time: datetime
    amount: float
    merchant_id: int
    mcc: int
    city: str
    state: str | None
    channel: str


@dataclass(slots=True)
class CustomerState:
    """What we remember about one customer. Small enough to store in Redis as JSON."""

    purchases: int = 0
    amount_sum: float = 0.0
    log_sum: float = 0.0
    log_square_sum: float = 0.0
    last_time: int | None = None
    recent: list[list[float]] = field(default_factory=list)  # [time, spend] in the last hour
    merchants: set[int] = field(default_factory=set)
    locations: set[str] = field(default_factory=set)

    def to_json(self) -> str:
        data = asdict(self)
        data["merchants"], data["locations"] = sorted(self.merchants), sorted(self.locations)
        return json.dumps(data)

    @classmethod
    def from_json(cls, text: str) -> "CustomerState":
        data = json.loads(text)
        data["merchants"], data["locations"] = set(data["merchants"]), set(data["locations"])
        return cls(**data)


def _seconds(moment: datetime) -> int:
    # Dataset times have no zone. Treating them as UTC gives the same answer on every machine.
    return int(moment.replace(tzinfo=UTC).timestamp())


def _is_online(tx: Transaction) -> bool:
    return tx.channel == "Online Transaction"


def _location(tx: Transaction) -> str:
    return f"{tx.city}|{tx.state or ''}"


def compute(state: CustomerState, tx: Transaction) -> tuple[float, ...]:
    """Features in FEATURES order. Reads the past only and does not change `state`."""
    now = _seconds(tx.event_time)
    if state.last_time is not None and now < state.last_time:
        raise ValueError("Transactions must arrive in time order for each customer")

    vs_usual = z = NAN
    if state.purchases >= MIN_HISTORY:
        vs_usual = tx.amount * state.purchases / state.amount_sum
        if tx.amount > 0:
            mean = state.log_sum / state.purchases
            variance = state.log_square_sum / state.purchases - mean * mean
            if variance > 1e-9:
                z = (math.log1p(tx.amount) - mean) / math.sqrt(variance)

    count, spend = 0, 0.0
    for time, paid in state.recent:
        if time > now - HOUR:
            count += 1
            spend += paid

    online = _is_online(tx)
    known = state.last_time is not None
    return (
        tx.amount,
        vs_usual,
        z,
        count,
        spend,
        (now - state.last_time) / 60 if known else NAN,
        float(tx.merchant_id not in state.merchants) if known else NAN,
        # Online payments have no physical location, so they are never a "new place".
        0.0 if online else (float(_location(tx) not in state.locations) if known else NAN),
        float(online),
        float(tx.channel == "Chip Transaction"),
        tx.event_time.hour,
        tx.event_time.isoweekday(),
        tx.mcc,
    )


def update(state: CustomerState, tx: Transaction) -> None:
    """Add a transaction to the customer's history, after it has been scored."""
    now = _seconds(tx.event_time)
    paid = max(tx.amount, 0.0)
    if tx.amount > 0:
        log = math.log1p(tx.amount)
        state.purchases += 1
        state.amount_sum += tx.amount
        state.log_sum += log
        state.log_square_sum += log * log
    state.recent = [item for item in state.recent if item[0] > now - HOUR]
    state.recent.append([now, paid])
    state.last_time = now
    state.merchants.add(tx.merchant_id)
    if not _is_online(tx):
        state.locations.add(_location(tx))
