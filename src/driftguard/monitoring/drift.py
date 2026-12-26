"""Population Stability Index: has the mix of values changed since the reference period?"""

import numpy as np

FLOOR = 1e-4  # stops an empty bin from making the index infinite
MAX_CATEGORIES = 31  # columns with few values are compared value by value


def make_bins(name: str, values: np.ndarray) -> dict:
    """Choose bins on reference data only. New data must never move them."""
    known = values[~np.isnan(values)]
    unique, counts = np.unique(known, return_counts=True)
    if name == "mcc" or len(unique) <= MAX_CATEGORIES:
        common = unique[np.argsort(-counts, kind="stable")][: 20 if name == "mcc" else None]
        bins = {"kind": "category", "values": common.tolist()}
    else:
        edges = np.unique(np.quantile(known, np.linspace(0.1, 0.9, 9)))
        bins = {"kind": "range", "edges": edges.tolist()}
    return {**bins, "shares": shares(bins, values).tolist()}


def shares(bins: dict, values: np.ndarray) -> np.ndarray:
    """Share of rows in each bin. Missing values, and unseen categories, get their own."""
    missing = np.isnan(values)
    known = values[~missing]
    if bins["kind"] == "category":
        counts = [np.count_nonzero(known == v) for v in bins["values"]]
        counts.append(len(known) - sum(counts))
    else:
        edges = bins["edges"]
        counts = np.bincount(np.digitize(known, edges), minlength=len(edges) + 1).tolist()
    return np.array([*counts, np.count_nonzero(missing)]) / len(values)


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Sum of (change in share) x log(ratio of shares). 0 means identical."""
    e, a = np.clip(expected, FLOOR, None), np.clip(actual, FLOOR, None)
    return float(np.sum((a - e) * np.log(a / e)))


def build_profile(columns: dict[str, np.ndarray]) -> dict:
    return {name: make_bins(name, values) for name, values in columns.items()}


def check_drift(
    profile: dict, columns: dict[str, np.ndarray], warning: float, alert: float, min_rows: int
) -> list[dict]:
    results = []
    for name, bins in profile.items():
        rows = len(columns[name])
        if rows < min_rows:
            results.append({"feature": name, "psi": None, "status": "not enough evidence"})
            continue
        value = psi(np.array(bins["shares"]), shares(bins, columns[name]))
        status = "alert" if value >= alert else "warning" if value >= warning else "ok"
        results.append({"feature": name, "psi": value, "status": status})
    return results
