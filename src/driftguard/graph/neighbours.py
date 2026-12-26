"""Links from each payment to earlier payments, for the graph neural network."""

from datetime import timedelta

import numpy as np
import polars as pl

from driftguard.data.load import ORDER

NOBODY = -1  # fills the gaps when there are fewer than `count` earlier payments
LINKS = ("customer", "merchant", "merchant_known")


def latest_before(group: np.ndarray, position: np.ndarray, count: int) -> np.ndarray:
    """For each row, the `count` rows of its group that come just before `position`.

    `position` counts rows within the group, so passing a row's own place gives the rows before it.
    """
    order = np.argsort(group, kind="stable")  # keeps time order within each group
    ids, start = np.unique(group[order], return_index=True)
    first = start[np.searchsorted(ids, group)]
    found = np.full((len(group), count), NOBODY, np.int32)
    for back in range(1, count + 1):
        exists = position >= back
        found[exists, back - 1] = order[(first + position - back)[exists]]
    return found


def place_in_group(group: np.ndarray) -> np.ndarray:
    order = np.argsort(group, kind="stable")
    _, start, sizes = np.unique(group[order], return_index=True, return_counts=True)
    place = np.empty(len(group), np.int64)
    place[order] = np.arange(len(group)) - np.repeat(start, sizes)
    return place


def known_in_group(group: np.ndarray, seconds: np.ndarray, delay: int) -> np.ndarray:
    """How many of the group's payments had a known result at the time of each row."""
    _, code = np.unique(group, return_inverse=True)
    width = int(seconds.max() - seconds.min()) + delay + 1
    moment = seconds - seconds.min()
    key = code.astype(np.int64) * width
    in_order = np.sort(key + moment)
    # A payment counts once `delay` seconds have passed, so "at or before now - delay".
    until = np.searchsorted(in_order, key + moment - delay, side="right")
    return np.maximum(until - np.searchsorted(in_order, key, side="left"), 0)


def find_neighbours(
    transactions: pl.DataFrame, delay: timedelta, count: int
) -> dict[str, np.ndarray]:
    """Row numbers of linked earlier payments. `transactions` must be in time order."""
    if not transactions.select(ORDER).equals(transactions.select(ORDER).sort(ORDER)):
        raise ValueError("Transactions must be in time order")
    seconds = transactions["event_time"].dt.epoch("s").to_numpy()
    customer, merchant = (transactions[c].to_numpy() for c in ("customer_id", "merchant_id"))
    known = known_in_group(merchant, seconds, int(delay.total_seconds()))
    return {
        "customer": latest_before(customer, place_in_group(customer), count),
        "merchant": latest_before(merchant, place_in_group(merchant), count),
        # Busy merchants see hundreds of payments a week, so their latest ones have no result yet.
        "merchant_known": latest_before(merchant, known, count),
    }
