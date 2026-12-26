"""What happens to one Kafka message. Plain functions, so they are tested without Kafka or Flink.

This file runs inside Flink's own image, so it may import only the standard library and
`features.core`.
"""

import json
import math
from datetime import datetime, timedelta

from driftguard.features.core import FEATURES, CustomerState, Transaction, compute, update

PAYMENTS = "payments"  # in: payments, and each customer's starting history
FEATURES_TOPIC = "payment-features"  # out: the payment, its features and the updated history
REFUSED = "refused-payments"  # out: messages that cannot be used, with the reason
DECISIONS = "decisions"  # out: written by the scoring worker after saving

TYPES = {
    "transaction_id": int, "customer_id": int, "card_id": str, "event_time": str, "amount": float,
    "merchant_id": int, "mcc": int, "city": str, "state": str, "channel": str,
}  # fmt: skip
CHANNELS = ("Chip Transaction", "Swipe Transaction", "Online Transaction")


def history_message(customer_id: int, state_json: str) -> str:
    """Sent before a customer's first payment. The same key keeps the two in order."""
    return json.dumps({"kind": "history", "customer_id": customer_id, "state": state_json})


def payment_message(row: dict, sent_at: float) -> str:
    row = {**row, "event_time": row["event_time"].isoformat()}
    return json.dumps({"kind": "payment", "sent_at": sent_at, **row})


def read_transaction(message: dict) -> Transaction:
    for name, kind in TYPES.items():
        value = message[name]
        allowed = (int, float) if kind is float else kind
        if (value is None and name == "state") or (
            isinstance(value, allowed) and not isinstance(value, bool)
        ):
            continue
        raise ValueError(f"{name} has the wrong type")
    if not math.isfinite(message["amount"]):
        raise ValueError("amount is not a number")
    if message["channel"] not in CHANNELS:
        raise ValueError("unknown channel")
    moment = datetime.fromisoformat(message["event_time"])
    if moment.tzinfo is not None:
        raise ValueError("event_time must not have a time zone")
    fields = {name: message[name] for name in Transaction._fields}
    return Transaction(**{**fields, "event_time": moment, "amount": float(message["amount"])})


def describe(state: CustomerState, tx: Transaction) -> dict:
    """The history right after `tx`, as Feast stores it.

    Many payments share a minute. Moving each history a few microseconds forward puts it after
    its own payment and before the next one. Without this, a payment would find itself in its
    own history.
    """
    same_moment = sum(time == state.last_time for time, _ in state.recent)
    return {
        "recorded_at": (tx.event_time + timedelta(microseconds=same_moment)).isoformat(
            timespec="microseconds"
        ),
        "purchases": state.purchases,
        "amount_sum": state.amount_sum,
        "log_sum": state.log_sum,
        "log_square_sum": state.log_square_sum,
        "last_time": state.last_time,
        "recent_times": [int(time) for time, _ in state.recent],
        "recent_spend": [float(spend) for _, spend in state.recent],
    }


def process(saved: str | None, key: str, text: str) -> tuple[str | None, str | None, str | None]:
    """Returns (new state, features message, refusal). Never raises on a bad message.

    An error here would make Flink restart, read the same message and fail again, forever.
    """
    try:
        message = json.loads(text)
        if str(message["customer_id"]) != key:
            raise ValueError("the key is not the customer")
        if message["kind"] == "history":
            CustomerState.from_json(message["state"])  # fails now if unreadable
            return json.dumps({"customer": message["state"], "ids": []}), None, None
        if message["kind"] != "payment":
            raise ValueError("unknown kind of message")
        tx = read_transaction(message)
        memory = json.loads(saved) if saved else {"customer": None, "ids": []}
        customer = memory["customer"]
        state = CustomerState.from_json(customer) if customer else CustomerState()
        # Older repeats fail the time order check, so only the latest moment's ids are kept.
        if message["transaction_id"] in memory["ids"]:
            raise ValueError("already received")
        values = compute(state, tx)
        before = state.last_time
        update(state, tx)
    except (ValueError, KeyError, TypeError) as error:
        reason = f"{type(error).__name__}: {error}"
        return None, None, json.dumps({"reason": reason, "message": text})

    ids = memory["ids"] if state.last_time == before else []
    answer = {
        **{name: message[name] for name in TYPES},
        "sent_at": message.get("sent_at"),
        "features": {
            name: None if math.isnan(value) else float(value)
            for name, value in zip(FEATURES, values, strict=True)
        },
        "history": describe(state, tx),
    }
    memory = {"customer": state.to_json(), "ids": [*ids, message["transaction_id"]]}
    return json.dumps(memory), json.dumps(answer), None
