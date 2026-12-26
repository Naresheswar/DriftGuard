"""Decide whether two sets of features are the same."""

import numpy as np

from driftguard.features.core import FEATURES

# `math.log1p` rounds the last digit differently on Windows and Linux, so features calculated on
# both can differ by about 0.0000000000001. Anything above this limit is a real difference.
TOLERANCE = 1e-9


def compare(found: np.ndarray, expected: np.ndarray) -> dict:
    exact = (found == expected) | (np.isnan(found) & np.isnan(expected))
    same = np.isclose(found, expected, rtol=TOLERANCE, atol=TOLERANCE, equal_nan=True)
    by_feature = zip(FEATURES, (~same).sum(axis=0), strict=True)
    return {
        "transactions": len(found),
        "rows_with_different_features": int((~same).any(axis=1).sum()),
        "rows_with_only_rounding_differences": int((same.all(axis=1) & ~exact.all(axis=1)).sum()),
        "by_feature": {name: int(count) for name, count in by_feature if count},
    }
