"""Build training features by replaying history through the live feature code."""

import numpy as np
import polars as pl

from driftguard.data.load import ORDER
from driftguard.features.core import FEATURES, CustomerState, Transaction, compute, update


def build_features(
    transactions: pl.DataFrame, states: dict[int, CustomerState] | None = None
) -> pl.DataFrame:
    """One row per transaction, in time order. Slower than SQL, but it cannot disagree with
    live scoring because it runs the same functions.

    Pass `states` to start from known histories; it is updated in place.
    """
    ordered = transactions.sort(ORDER)
    states = {} if states is None else states
    values = np.empty((ordered.height, len(FEATURES)))
    for i, row in enumerate(ordered.select(Transaction._fields).iter_rows()):
        tx = Transaction._make(row)
        state = states.setdefault(tx.customer_id, CustomerState())
        values[i] = compute(state, tx)
        update(state, tx)
    return pl.DataFrame(values, schema=list(FEATURES), orient="row").insert_column(
        0, ordered["transaction_id"]
    )
