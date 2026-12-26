"""Reusable leakage check. Phase 2 will run every feature through it."""

from collections.abc import Callable

import polars as pl
from polars.testing import assert_frame_equal

from driftguard.data.load import ORDER


def assert_past_only(
    compute: Callable[[pl.DataFrame], pl.DataFrame], transactions: pl.DataFrame, checks: int = 25
) -> None:
    """A row's value must not change when everything after that row is deleted."""
    ordered = transactions.sort(ORDER)
    full = compute(ordered).sort("transaction_id")
    for i in range(1, checks + 1):
        seen = ordered.head(max(1, ordered.height * i // (checks + 1)))
        partial = compute(seen).sort("transaction_id")
        expected = full.join(seen, on="transaction_id", how="semi", maintain_order="left")
        assert_frame_equal(partial, expected, check_exact=True)
