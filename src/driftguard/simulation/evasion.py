"""Stress test (simulated): a fraudster who changes a payment slightly to avoid being flagged.

It uses only this project's own model and synthetic data. Changes go through the same feature code
as real payments, so an altered amount also alters every feature built on it.

Simplification: a delayed payment is not affected by what the customer does in the meantime.
"""

from collections import OrderedDict
from collections.abc import Callable
from datetime import timedelta

import numpy as np
import polars as pl

from driftguard.config import Config
from driftguard.data.load import ORDER
from driftguard.evaluation.metrics import Costs, evaluate
from driftguard.features.core import FEATURES, CustomerState, Transaction, compute, update
from driftguard.models.fraud_model import FraudModel, XgboostScorer
from driftguard.models.train import make_parts

AMOUNTS = (0.9, 0.75, 0.5)
HOURS = (1, 2, 3)
TRIES = 10


def change_amount(share: float) -> Callable:
    return lambda tx, places, rng: tx._replace(amount=round(tx.amount * share, 2))


def change_time(hours: int) -> Callable:
    return lambda tx, places, rng: tx._replace(event_time=tx.event_time + timedelta(hours=hours))


def change_merchant(tx: Transaction, places: list, rng: np.random.Generator) -> Transaction:
    """Pay somewhere this customer has paid before, in the same way (online or in person)."""
    online = tx.channel == "Online Transaction"
    usual = [p for p in places if (p[4] == "Online Transaction") == online]
    if not usual:
        return tx
    merchant, mcc, city, state, channel = usual[rng.integers(len(usual))]
    return tx._replace(merchant_id=merchant, mcc=mcc, city=city, state=state, channel=channel)


def change_everything(tx: Transaction, places: list, rng: np.random.Generator) -> Transaction:
    tx = change_amount(rng.uniform(0.5, 1))(tx, places, rng)
    tx = change_time(int(rng.integers(0, 4)))(tx, places, rng)
    return change_merchant(tx, places, rng) if rng.random() < 0.5 else tx


SINGLE = {
    **{f"amount {share - 1:+.0%}": change_amount(share) for share in AMOUNTS},
    **{f"{hours} h later": change_time(hours) for hours in HOURS},
    "a merchant the customer knows": change_merchant,
}


def make_attempts(transactions: pl.DataFrame, fraud_ids: set[int], seed: int) -> pl.DataFrame:
    """Every fraud as it was, with each single change, and with `TRIES` random mixtures.

    The history of each customer is replayed, so each attempt is judged at the right moment.
    """
    rng, rows = np.random.default_rng(seed), []
    states: dict[int, CustomerState] = {}
    places: dict[int, OrderedDict] = {}
    columns = ["transaction_id", *Transaction._fields]
    for transaction_id, *values in transactions.sort(ORDER).select(columns).iter_rows():
        tx = Transaction._make(values)
        state = states.setdefault(tx.customer_id, CustomerState())
        seen = places.setdefault(tx.customer_id, OrderedDict())
        if transaction_id in fraud_ids:
            known = list(seen.values())
            attempts = [("as it was", tx)]
            attempts += [(name, change(tx, known, rng)) for name, change in SINGLE.items()]
            attempts += [(f"try {i}", change_everything(tx, known, rng)) for i in range(TRIES)]
            for name, attempt in attempts:
                rows.append((transaction_id, tx.customer_id, name, *compute(state, attempt)))
        else:
            seen[tx.merchant_id] = (tx.merchant_id, tx.mcc, tx.city, tx.state, tx.channel)
            seen.move_to_end(tx.merchant_id)
            if len(seen) > 20:
                seen.popitem(last=False)
        update(state, tx)
    kinds = {"transaction_id": pl.Int64, "customer_id": pl.Int32, "attempt": pl.String}
    return pl.DataFrame(rows, schema=kinds | dict.fromkeys(FEATURES, pl.Float64), orient="row")


def measure(model: FraudModel, attempts: pl.DataFrame) -> dict:
    """How often a fraud that would have been caught gets through after a change."""
    x = attempts.select(model.scorer.features).to_numpy()
    scored = attempts.select("transaction_id", "attempt", "amount").with_columns(
        flagged=pl.Series(model.predict(x) == 1)
    )
    caught = scored.filter((pl.col("attempt") == "as it was") & pl.col("flagged"))
    total = scored["transaction_id"].n_unique()
    judged = scored.join(caught.select("transaction_id", full="amount"), on="transaction_id")
    result = {"frauds": total, "caught_unchanged": caught.height, "changes": {}}
    if not caught.height:
        return result

    def facts(rows: pl.DataFrame) -> dict:
        free = rows.filter(~pl.col("flagged"))
        return {
            "got_through": free.height / caught.height,
            "money_taken": float(free["amount"].sum() / caught["amount"].sum()),
        }

    for name in SINGLE:
        result["changes"][name] = facts(judged.filter(pl.col("attempt") == name))
    # The fraudster repeats random mixtures and stops at the first one that is not flagged.
    tries = judged.filter(pl.col("attempt").str.starts_with("try "))
    for count in (1, 3, TRIES):
        allowed = tries.filter(pl.col("attempt").str.slice(4).cast(pl.Int32) < count)
        first = allowed.sort("flagged", "attempt").unique("transaction_id", keep="first")
        result["changes"][f"up to {count} random mixtures"] = facts(first)
    return result


def harden(
    champion: FraudModel, transactions: pl.DataFrame, labels: pl.DataFrame, cfg: Config
) -> dict:
    """Attack the live model, then a model that has also learned from attempted evasions.

    The second model learns from changes made to older frauds, with other random choices than the
    ones it is tested on. Both are tested on the validation period.
    """
    split, train_cfg = cfg.split, cfg.training
    seen = transactions.filter(pl.col("event_time") < split.stream_start)
    frauds = seen.join(labels.filter("is_fraud"), on="transaction_id", how="semi")
    known = train_cfg.calibrate_start - cfg.label_delay  # as for the first model
    training = frauds.filter(pl.col("event_time").is_between(split.train_start, known))
    testing = frauds.filter(pl.col("event_time") >= split.valid_start)
    print("Replaying history and trying every change...", flush=True)
    ids = [set(part["transaction_id"].to_list()) for part in (training, testing)]
    attempts = make_attempts(seen, ids[0] | ids[1], cfg.seed)
    first, last = (attempts.filter(pl.col("transaction_id").is_in(list(i))) for i in ids)

    features = champion.scorer.features
    rows = pl.read_parquet(cfg.processed_dir / "features.parquet").join(
        transactions.select("transaction_id", "customer_id", "event_time"),
        on="transaction_id",
        maintain_order="left",
    )
    parts = make_parts(rows, labels, cfg)
    fit, calibrate, valid = (parts[k] for k in ("fit_and_tune", "calibrate", "valid"))
    # Each fraud's versions share one vote, so evasions do not outweigh real frauds.
    added = first.filter(pl.col("attempt") != "as it was")
    share = 1 / (added.height / first["transaction_id"].n_unique())
    x = np.vstack([fit.x(features), added.select(features).to_numpy().astype(np.float32)])
    y = np.append(fit.y, np.ones(added.height, bool))
    weight = np.append(np.ones(len(fit.y)), np.full(added.height, share))
    costs = Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier)
    hardened = FraudModel(XgboostScorer(features, champion.scorer.params))
    hardened.fit(x, y, sample_weight=weight)
    hardened.calibrate(calibrate.x(features), calibrate.y, calibrate.amounts, costs)

    result = {}
    for name, model in (("current", champion), ("trained on evasions", hardened)):
        score = model.predict_proba(valid.x(features))[:, 1]
        usual = evaluate(valid.y, score, valid.amounts, model.threshold_, costs, cfg.max_fpr)
        keys = ("pr_auc", "recall_at_max_fpr", "alerts", "frauds_caught", "total_cost")
        result[name] = measure(model, last) | {"ordinary": {k: usual[k] for k in keys}}
    return result
