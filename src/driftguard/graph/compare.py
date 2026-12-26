"""Do links between customers and merchants help? A fair test of trees against networks.

Every model is tuned on the same period, trained on the same rows, calibrated the same way and
repeated with several seeds. The validation period is for choosing. The stream is opened once, by
`graph-compare --stream`, for models that are already finished.
"""

import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import optuna
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from driftguard.config import Config
from driftguard.data.load import ORDER
from driftguard.evaluation.metrics import (
    Costs,
    FastPrAuc,
    calibration,
    choose_threshold,
    evaluate,
)
from driftguard.evaluation.shortcuts import shortcut_rows
from driftguard.features.core import FEATURES
from driftguard.graph.features import GRAPH, STRUCTURE, build_graph_features
from driftguard.graph.neighbours import find_neighbours
from driftguard.models.fraud_model import XgboostScorer
from driftguard.models.train import LOOKUP, Part, make_parts, tune_xgboost

TREES = {
    "xgboost": FEATURES,
    "xgboost + merchant activity": FEATURES + STRUCTURE,
    "xgboost + all graph features": FEATURES + GRAPH,
}
NETWORKS = ("network without links", "graph neural network")
BASE = "xgboost"


@dataclass
class Finished:
    """A trained model reduced to what is needed to score more payments later."""

    scorer: object  # XgboostScorer, or a network's weights and settings
    calibrator: LogisticRegression
    threshold: float

    def probability(self, margin: np.ndarray) -> np.ndarray:
        return self.calibrator.predict_proba(margin.reshape(-1, 1))[:, 1]


def folder(cfg: Config) -> Path:
    path = cfg.processed_dir / "graph"
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_table(cfg: Config) -> None:
    """Customer and graph features for every payment, the stream included. Saved once.

    The customer features come from `driftguard features` and `driftguard experiment`.
    """
    path = folder(cfg) / "table.parquet"
    if path.exists():
        return
    processed, start = cfg.processed_dir, cfg.split.stream_start
    sources = [processed / "features.parquet", processed / "experiment" / "none.parquet"]
    if not all(p.exists() for p in sources):
        raise FileNotFoundError("Run `driftguard features` and `driftguard experiment` first.")
    columns = [pl.col(f).cast(pl.Float64 if f == "amount" else pl.Float32) for f in FEATURES]
    stream = pl.scan_parquet(sources[1]).filter(pl.col("event_time") >= start)
    base = pl.concat(
        [part.select("transaction_id", *columns) for part in (pl.scan_parquet(sources[0]), stream)]
    ).collect()
    facts = ["transaction_id", "customer_id", "merchant_id", "event_time", "channel"]
    payments = pl.scan_parquet(processed / "transactions.parquet").select(facts).collect()
    payments = payments.sort(ORDER)
    if not payments["transaction_id"].equals(base["transaction_id"]):
        raise ValueError("Features are out of date. Run `driftguard features` again.")
    labels = pl.scan_parquet(processed / "labels.parquet")
    truth = labels.select("transaction_id", "is_fraud", "available_at").collect()
    print(f"Building graph features for {payments.height:,} payments...", flush=True)
    graph = build_graph_features(payments, truth)
    pl.concat(
        [payments, base.drop("transaction_id"), graph.drop("transaction_id")], how="horizontal"
    ).join(
        truth.select("transaction_id", "is_fraud"),
        on="transaction_id",
        maintain_order="left",
        validate="1:1",
    ).write_parquet(path)


def load_table(cfg: Config, stream: bool) -> pl.DataFrame:
    rows = pl.scan_parquet(folder(cfg) / "table.parquet")
    if not stream:
        rows = rows.filter(pl.col("event_time") < cfg.split.stream_start)
    return rows.with_row_index("row").collect()


def load_graph(rows: pl.DataFrame, cfg: Config, count: int = 10):
    import torch

    from driftguard.graph.network import make_graph

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return make_graph(
        rows.select(pl.col(f).cast(pl.Float32) for f in FEATURES).to_numpy(),
        rows["event_time"].dt.epoch("s").to_numpy(),
        rows["customer_id"].to_numpy(),
        rows["is_fraud"].to_numpy(),
        find_neighbours(rows, cfg.label_delay, count),
        int(cfg.label_delay.total_seconds()),
        (rows["event_time"] < cfg.training.tune_start).to_numpy(),
        device,
    )


def tune_network(graph, parts: dict[str, Part], links: tuple[str, ...], trials: int, seed: int):
    """The same idea as for XGBoost: settings and length come from the tuning period."""
    from driftguard.graph.network import scores, train

    fit, tune = parts["fit"].rows["row"].to_numpy(), parts["tune"].rows["row"].to_numpy()

    def objective(trial: optuna.Trial) -> float:
        settings = {
            "links": links,
            "width": trial.suggest_categorical("width", [32, 64, 128]),
            "dropout": trial.suggest_float("dropout", 0, 0.4),
            "learning_rate": trial.suggest_float("learning_rate", 3e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True),
            "fraud_weight": trial.suggest_float("fraud_weight", 0.3, 10, log=True),
            "honest_rows": trial.suggest_categorical("honest_rows", [100_000, 300_000]),
        }
        results = []

        def after_epoch(network, epoch: int) -> bool:
            found = average_precision_score(parts["tune"].y, scores(network, graph, tune))
            results.append(found)
            return epoch - int(np.argmax(results)) > 4  # nothing better for four epochs

        train(graph, fit, settings, seed, epochs=25, after_epoch=after_epoch)
        trial.set_user_attr("epochs", int(np.argmax(results)) + 1)
        print(f"    trial {trial.number}: {max(results):.4f} {trial.params}", flush=True)
        return max(results)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    best = study.best_trial
    return {"links": links, **best.params, **best.user_attrs}, best.value


def finish(scorer, margin: np.ndarray, part: Part, costs: Costs) -> Finished:
    """The same calibration and threshold choice as the live model."""
    calibrator = LogisticRegression(alpha=0.0).fit(margin.reshape(-1, 1), part.y)
    probability = calibrator.predict_proba(margin.reshape(-1, 1))[:, 1]
    return Finished(scorer, calibrator, choose_threshold(part.y, probability, part.amounts, costs))


def margins(name: str, model: Finished, rows: pl.DataFrame, graph) -> np.ndarray:
    if name in TREES:
        x = rows.select(TREES[name]).to_numpy().astype(np.float32)
        return np.asarray(model.scorer.margin(x), np.float64)
    from driftguard.graph.network import PaymentNetwork, scores

    settings = {k: model.scorer["settings"][k] for k in ("links", "width", "dropout")}
    network = PaymentNetwork(graph, **settings).to(graph.seconds.device)
    network.load_state_dict(model.scorer["weights"])
    return scores(network, graph, rows["row"].to_numpy())


def fit_all(rows: pl.DataFrame, labels: pl.DataFrame, cfg: Config, trials: int) -> dict:
    """Tune once, then train one model per seed. Finished models are saved, so this can resume."""
    from driftguard.graph.network import LINKS, train

    parts = make_parts(rows.drop("is_fraud"), labels, cfg)
    fit, cal = parts["fit_and_tune"], parts["calibrate"]
    costs = Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier)
    graph, facts = None, {}
    for name in (*TREES, *NETWORKS):
        path = folder(cfg) / f"{name.replace(' ', '_')}.pkl"
        if not path.exists():
            started = time.perf_counter()
            models = []
            if name in TREES:
                features = TREES[name]
                settings, history = tune_xgboost(parts, features, cfg)
                best = max(h["pr_auc"] for h in history)
                for seed in cfg.experiment.seeds:
                    scorer = XgboostScorer(features, {**settings, "random_state": seed})
                    scorer.fit(fit.x(features), fit.y)
                    margin = np.asarray(scorer.margin(cal.x(features)), np.float64)
                    models.append(finish(scorer, margin, cal, costs))
            else:
                graph = graph or load_graph(rows, cfg)
                links = LINKS if name == "graph neural network" else ()
                settings, best = tune_network(graph, parts, links, trials, cfg.training.seed)
                for seed in cfg.experiment.seeds:
                    where = fit.rows["row"].to_numpy()
                    network = train(graph, where, settings, seed, settings["epochs"])
                    weights = {k: v.cpu() for k, v in network.state_dict().items()}
                    model = Finished({"settings": settings, "weights": weights}, None, 0.0)
                    margin = margins(name, model, cal.rows, graph)
                    models.append(finish(model.scorer, margin, cal, costs))
            seconds = time.perf_counter() - started
            saved = {"models": models, "settings": settings, "tuned": best, "seconds": seconds}
            path.write_bytes(pickle.dumps(saved))
        saved = pickle.loads(path.read_bytes())
        facts[name] = saved
        print(
            f"  {name:<30}tuning PR-AUC {saved['tuned']:.4f} ({saved['seconds']:.0f}s)", flush=True
        )
    return facts


def resampled(y, score: np.ndarray, position: np.ndarray, draws: list) -> np.ndarray:
    """PR-AUC of one model for everyone, then for each random draw of customers."""
    ranked = FastPrAuc(y, score)
    who = position[ranked.order]
    ranked.order = slice(None)  # the weights below are already in ranked order
    return np.array([ranked(times[who]) for times in draws])


def gain(new: list, old: list) -> dict:
    """Average PR-AUC gain over the seeds, with an interval from resampling customers."""
    each = np.mean([a - b for a, b in zip(new, old, strict=True)], axis=0)
    low, high = np.percentile(each[1:], [2.5, 97.5])
    return {"gain": float(each[0]), "low": float(low), "high": float(high)}


def score_all(facts: dict, rows: pl.DataFrame, graph) -> dict[str, list[np.ndarray]]:
    return {
        name: [m.probability(margins(name, m, rows, graph)) for m in saved["models"]]
        for name, saved in facts.items()
    }


def judge(facts: dict, rows: pl.DataFrame, kept: dict, easy: np.ndarray, cfg: Config) -> dict:
    y, amounts = rows["is_fraud"].to_numpy(), rows["amount"].to_numpy()
    costs = Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier)
    results = {}
    for name, saved in facts.items():
        each = []
        for model, p in zip(saved["models"], kept[name], strict=True):
            found = evaluate(y, p, amounts, model.threshold, costs, cfg.max_fpr)
            found["pr_auc_without_shortcut_rows"] = float(
                average_precision_score(y[~easy], p[~easy])
            )
            found["predicted_to_actual"] = calibration(y, p)["predicted_to_actual"]
            each.append(found)
        keys = [k for k, v in each[0].items() if isinstance(v, int | float)]
        results[name] = {
            k: {
                "mean": float(np.mean([e[k] for e in each])),
                "min": float(min(e[k] for e in each)),
                "max": float(max(e[k] for e in each)),
            }
            for k in keys
        }
        r = results[name]
        print(
            f"  {name:<30}PR-AUC {r['pr_auc']['mean']:.4f} "
            f"({r['pr_auc']['min']:.4f}-{r['pr_auc']['max']:.4f})  "
            f"recall at 1% {r['recall_at_max_fpr']['mean']:.4f}  "
            f"cost {r['total_cost']['mean']:,.0f}",
            flush=True,
        )
    ids, position = np.unique(rows["customer_id"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(cfg.seed)
    draws = [np.ones(len(ids), np.int64)] + [
        np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
        for _ in range(cfg.bootstrap_samples)
    ]
    with ThreadPoolExecutor(6) as pool:
        values = {
            name: list(pool.map(lambda p: resampled(y, p, position, draws), scores))
            for name, scores in kept.items()
        }

    def against(new: str, old: str) -> dict:
        return gain(values[new], values[old])

    gains = {f"{n} vs {BASE}": against(n, BASE) for n in facts if n != BASE}
    gains[f"{NETWORKS[1]} vs {NETWORKS[0]}"] = against(NETWORKS[1], NETWORKS[0])
    best = "xgboost + all graph features"
    gains[f"{NETWORKS[1]} vs {best}"] = against(NETWORKS[1], best)
    for name, value in gains.items():
        print(f"  {name:<58}{value['gain']:+.4f} [{value['low']:+.4f}, {value['high']:+.4f}]")
    return {"rows": len(y), "frauds": int(y.sum()), "models": results, "pr_auc_gains": gains}


def compare(labels: pl.DataFrame, cfg: Config, stream: bool, trials: int) -> dict:
    build_table(cfg)
    rows = load_table(cfg, stream)
    if stream and not (folder(cfg) / "graph_neural_network.pkl").exists():
        raise ValueError("Run `driftguard graph-compare` first, then --stream once at the end.")
    before = rows.filter(pl.col("event_time") < cfg.split.stream_start) if stream else rows
    print("Training (finished models are reused)...", flush=True)
    facts = fit_all(before, labels, cfg, trials)
    known = before.filter(pl.col("event_time") < cfg.training.calibrate_start - cfg.label_delay)
    known = known.filter(pl.col("event_time") >= cfg.split.train_start)
    graph = load_graph(rows, cfg)
    if not stream:
        periods = {"validation": (cfg.split.valid_start, cfg.split.stream_start)}
    else:
        s = cfg.split
        middle = [s.stream_start.replace(year=s.stream_start.year + n) for n in (1, 2)]
        periods = {
            "whole stream": (s.stream_start, s.stream_end),
            str(s.stream_start.year): (s.stream_start, middle[0]),
            str(middle[0].year): (middle[0], middle[1]),
            str(middle[1].year): (middle[1], s.stream_end),
        }
    found = {}
    # The first period holds all the others, so everything is scored only once.
    whole = rows.filter(
        pl.col("event_time").is_between(*next(iter(periods.values())), closed="left")
    )
    scores = score_all(facts, whole, graph)
    for title, (start, end) in periods.items():
        inside = whole["event_time"].is_between(start, end, closed="left")
        part, mask = whole.filter(inside), inside.to_numpy()
        kept = {name: [p[mask] for p in each] for name, each in scores.items()}
        print(f"\n{title}: {part.height:,} payments, {part['is_fraud'].sum():,} frauds", flush=True)
        found[title] = judge(facts, part, kept, shortcut_rows(known, part, LOOKUP), cfg)
    settings = {
        n: {"tuned_pr_auc": f["tuned"], "seconds": f["seconds"], **f["settings"]}
        for n, f in facts.items()
    }
    return {"settings": settings, "network_trials": trials, "periods": found}
