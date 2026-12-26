"""Turn what Feast looked up into model features, using the shared `compute`."""

import math
from datetime import UTC, datetime
from typing import Any

from driftguard.features.core import FEATURES, CustomerState, Transaction, compute


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def payment_features(inputs: dict[str, Any]) -> dict[str, list[float]]:
    """Feast passes columns: each name holds one value per payment."""
    names = list(inputs)
    rows = [dict(zip(names, row, strict=True)) for row in zip(*inputs.values(), strict=True)]
    results = [_one(row) for row in rows]
    return {name: [r[i] for r in results] for i, name in enumerate(FEATURES)}


def _one(row: dict[str, Any]) -> tuple[float, ...]:
    # Feast only answers "has this customer been here before?", so any stand-in id will do.
    tx = Transaction(
        customer_id=0,
        event_time=datetime.fromtimestamp(int(row["paid_at"]), UTC).replace(tzinfo=None),
        amount=float(row["paid_amount"]),
        merchant_id=0,
        mcc=int(row["paid_mcc"]),
        city="",
        state=None,
        channel=row["paid_channel"],
    )
    state = CustomerState()
    if not _missing(row["last_time"]):
        state = CustomerState(
            purchases=int(row["purchases"]),
            amount_sum=float(row["amount_sum"]),
            log_sum=float(row["log_sum"]),
            log_square_sum=float(row["log_square_sum"]),
            last_time=int(row["last_time"]),
            recent=[list(r) for r in zip(row["recent_times"], row["recent_spend"], strict=True)],
            merchants=set() if _missing(row["merchant_seen"]) else {0},
            locations=set() if _missing(row["place_seen"]) else {"|"},
        )
    return tuple(float(value) for value in compute(state, tx))
