"""Train a challenger on everything known at a given moment."""

import numpy as np
import polars as pl

from driftguard.config import Config
from driftguard.evaluation.metrics import Costs
from driftguard.models.fraud_model import FraudModel, XgboostScorer


def held_out(customers: pl.Series, share: float, seed: int) -> pl.Series:
    """Pick whole customers, so one person's linked frauds never sit on both sides."""
    ids = np.sort(customers.unique().to_numpy())
    chosen = np.random.default_rng(seed).choice(ids, max(1, int(len(ids) * share)), replace=False)
    return customers.is_in(chosen.tolist())


def split_rows(rows: pl.DataFrame, cfg: Config) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Rows to fit on, and the held-out customers' most recent rows to calibrate on."""
    limits = cfg.lifecycle
    aside = held_out(rows["customer_id"], limits.holdout_customers, cfg.training.seed)
    fit, rest = rows.filter(~aside), rows.filter(aside).sort("event_time", descending=True)
    frauds = rest["is_fraud"].cast(pl.Int64).cum_sum()
    found = int(rest["is_fraud"].sum())
    if found < limits.min_calibration_frauds:
        raise ValueError(
            f"Only {found} frauds to calibrate on; {limits.min_calibration_frauds} are needed"
        )
    # Newest rows back to the point where there are enough frauds, or all of them.
    enough = frauds >= min(found, limits.calibration_frauds)
    return fit, rest.head(int(enough.arg_max()) + 1)


def fit_challenger(
    rows: pl.DataFrame,
    champion: XgboostScorer,
    cfg: Config,
    reviewed: pl.DataFrame | None = None,
) -> FraudModel:
    """Fit on most customers, then calibrate on the others' most recent frauds.

    Splitting by time instead would keep the newest frauds out of fitting, and those are the
    ones a retrained model most needs to learn. The silent test on later data is the real exam,
    so nothing is judged on this split. The champion's settings are reused: a full search takes
    about 12 minutes, and the rules would reject a bad result anyway.

    `reviewed` holds analysts' decisions on newer payments. People look at unusual payments first,
    so these are used for fitting only: calibration needs a fair sample.
    """
    fit, recent = split_rows(rows, cfg)
    if reviewed is not None and reviewed.height:
        aside = held_out(rows["customer_id"], cfg.lifecycle.holdout_customers, cfg.training.seed)
        others = set(rows["customer_id"].filter(aside).to_list())
        new = reviewed.filter(~pl.col("customer_id").is_in(list(others)))
        fit = pl.concat([fit, new.select(fit.columns)])
    features = champion.features
    params = {**champion.params, "random_state": cfg.training.seed}
    model = FraudModel(XgboostScorer(features, params))
    model.fit(fit.select(features).to_numpy(), fit["is_fraud"].to_numpy())
    return model.calibrate(
        recent.select(features).to_numpy(),
        recent["is_fraud"].to_numpy(),
        recent["amount"].to_numpy(),
        Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier),
    )
