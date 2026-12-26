"""Tune, fit, calibrate and measure the models, recording every run in MLflow."""

import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import optuna
import polars as pl
from sklearn.metrics import average_precision_score

from driftguard.config import Config
from driftguard.data.split import period, with_known_labels
from driftguard.evaluation.metrics import (
    Costs,
    calibration,
    choose_threshold,
    evaluate,
    paired_pr_auc_gain,
    pr_auc_interval,
)
from driftguard.evaluation.shortcuts import lookup_scores, shortcut_rows
from driftguard.features.core import FEATURES
from driftguard.models.fraud_model import FraudModel, LogisticScorer, RuleScorer, XgboostScorer

NO_MCC = tuple(f for f in FEATURES if f != "mcc")
LOOKUP = ["merchant_id", "channel"]


@dataclass
class Part:
    """Rows from one stretch of time, with labels known by the given moment."""

    rows: pl.DataFrame

    def x(self, features: tuple[str, ...]) -> np.ndarray:
        return self.rows.select(features).to_numpy().astype(np.float32)

    @property
    def y(self) -> np.ndarray:
        return self.rows["is_fraud"].to_numpy()

    @property
    def amounts(self) -> np.ndarray:
        return self.rows["amount"].to_numpy()

    @property
    def customers(self) -> np.ndarray:
        return self.rows["customer_id"].to_numpy()


def make_parts(rows: pl.DataFrame, labels: pl.DataFrame, cfg: Config) -> dict[str, Part]:
    s, t = cfg.split, cfg.training
    train = period(rows, s, "train")

    def before(df: pl.DataFrame, moment) -> pl.DataFrame:
        return df.filter(pl.col("event_time") < moment)

    def since(df: pl.DataFrame, moment) -> pl.DataFrame:
        return df.filter(pl.col("event_time") >= moment)

    middle = before(since(train, t.tune_start), t.calibrate_start)
    choices = {
        "fit": (before(train, t.tune_start), t.tune_start),
        "tune": (middle, t.calibrate_start),
        "fit_and_tune": (before(train, t.calibrate_start), t.calibrate_start),
        "calibrate": (since(train, t.calibrate_start), s.valid_start),
        # Only used to judge finished models, so it can wait for all of its labels.
        "valid": (period(rows, s, "valid"), s.stream_start + cfg.label_delay),
    }
    return {k: Part(with_known_labels(df, labels, moment)) for k, (df, moment) in choices.items()}


def tune_xgboost(
    parts: dict[str, Part], features: tuple[str, ...], cfg: Config
) -> tuple[dict, list[dict]]:
    """Let Optuna search for good settings. Validation data is never used here."""
    x, y = parts["fit"].x(features), parts["fit"].y
    x_tune, y_tune = parts["tune"].x(features), parts["tune"].y
    seed = cfg.training.seed

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 30, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1, 300, log=True),
        }
        scorer = XgboostScorer(
            features,
            {
                **params,
                "n_estimators": 600,
                "early_stopping_rounds": 30,
                "eval_metric": "aucpr",
                "random_state": seed,
            },
        ).fit(x, y, eval_set=[(x_tune, y_tune)], verbose=False)
        trial.set_user_attr("n_estimators", scorer.model_.best_iteration + 1)
        return average_precision_score(y_tune, scorer.margin(x_tune))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=cfg.training.optuna_trials)
    best = study.best_trial
    history = [{"pr_auc": t.value, **t.params, **t.user_attrs} for t in study.trials]
    return {**best.params, **best.user_attrs, "random_state": seed}, history


def measure(
    probability: np.ndarray, threshold: float, valid: Part, easy: np.ndarray, cfg: Config
) -> dict:
    """All validation metrics for one model. `easy` marks rows the lookup already gives away."""
    costs = Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier)
    y = valid.y
    result = evaluate(y, probability, valid.amounts, threshold, costs, cfg.max_fpr)
    result["pr_auc_95_interval"] = pr_auc_interval(
        y, probability, valid.customers, cfg.bootstrap_samples, cfg.seed
    )
    result["pr_auc_without_shortcut_rows"] = (
        float(average_precision_score(y[~easy], probability[~easy])) if y[~easy].any() else None
    )
    result["calibration"] = calibration(y, probability)
    return result


def start_mlflow(cfg: Config) -> None:
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    if mlflow.get_experiment_by_name(cfg.mlflow.experiment) is None:
        mlflow.create_experiment(
            cfg.mlflow.experiment, artifact_location=cfg.mlflow.artifact_dir.absolute().as_uri()
        )
    mlflow.set_experiment(cfg.mlflow.experiment)


def _log_run(
    name: str, params: dict, result: dict, extras: dict, model: FraudModel | None, x: np.ndarray
) -> str:
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(params)
        numbers = {k: v for k, v in result.items() if isinstance(v, int | float)}
        numbers |= {f"calibration_{k}": v for k, v in result["calibration"].items() if k != "table"}
        mlflow.log_metrics({f"valid_{k}": float(v) for k, v in numbers.items()})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "details.json"
            path.write_text(json.dumps({"result": result, **extras}, indent=2, default=str))
            mlflow.log_artifact(str(path))
        if model is not None:
            info = mlflow.sklearn.log_model(
                model, name="model", serialization_format="cloudpickle", input_example=x[:2]
            )
            # A saved model that scores differently would be useless, so check it now.
            reloaded = mlflow.sklearn.load_model(info.model_uri)
            if not np.array_equal(reloaded.predict_proba(x), model.predict_proba(x)):
                raise ValueError(f"{name}: scores changed after saving and loading")
        return run.info.run_id


def train_all(rows: pl.DataFrame, labels: pl.DataFrame, cfg: Config, data_sha: str) -> dict:
    """`rows` holds transactions joined with their features, from before the stream only."""
    parts = make_parts(rows, labels, cfg)
    costs = Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier)
    fit, cal, valid = parts["fit_and_tune"], parts["calibrate"], parts["valid"]
    for name, part in parts.items():
        print(f"  {name:<14}{part.rows.height:>10,} rows {int(part.y.sum()):>6,} frauds")
    start_mlflow(cfg)
    common = {
        "data_sha256": data_sha,
        "seed": cfg.training.seed,
        "label_delay_days": cfg.label_delay.days,
        "false_alarm_cost": cfg.false_alarm_cost,
        "missed_fraud_multiplier": cfg.missed_fraud_multiplier,
        **{f"split_{k}": str(v.date()) for k, v in vars(cfg.split).items()},
        "tune_start": str(cfg.training.tune_start.date()),
        "calibrate_start": str(cfg.training.calibrate_start.date()),
    }

    # The shortcut found in Phase 1, scored as a rival. Models must beat it to impress.
    lookup = lookup_scores(fit.rows, valid.rows, LOOKUP)
    easy = shortcut_rows(fit.rows, valid.rows, LOOKUP)
    threshold = choose_threshold(
        cal.y, lookup_scores(fit.rows, cal.rows, LOOKUP), cal.amounts, costs
    )
    results = {"merchant_lookup": measure(lookup, threshold, valid, easy, cfg)}
    scores = {"merchant_lookup": lookup}
    _log_run(
        "merchant_lookup",
        {**common, "features": "+".join(LOOKUP)},
        results["merchant_lookup"],
        {},
        None,
        np.empty(0),
    )

    plans = [
        ("rule", NO_MCC, RuleScorer),
        ("logistic", NO_MCC, LogisticScorer),
        ("logistic_mcc", FEATURES, LogisticScorer),
        ("xgboost", NO_MCC, XgboostScorer),
        ("xgboost_mcc", FEATURES, XgboostScorer),
    ]
    for name, features, scorer in plans:
        started = time.perf_counter()
        params, extras = {}, {}
        if scorer is XgboostScorer:
            params, extras["optuna_trials"] = tune_xgboost(parts, features, cfg)
            model = FraudModel(XgboostScorer(features, params))
        else:
            model = FraudModel(scorer(features))
        model.fit(fit.x(features), fit.y).calibrate(cal.x(features), cal.y, cal.amounts, costs)
        if scorer is XgboostScorer:
            gain = model.scorer.model_.feature_importances_
            extras["importance"] = dict(
                sorted(zip(features, map(float, gain), strict=True), key=lambda i: -i[1])
            )
        x = valid.x(features)
        scores[name] = model.predict_proba(x)[:, 1]
        result = measure(scores[name], model.threshold_, valid, easy, cfg)
        before = calibration(valid.y, model.uncalibrated(x))
        result["predicted_to_actual_before_calibration"] = before["predicted_to_actual"]
        result["seconds"] = time.perf_counter() - started
        run_params = {**common, "features": ",".join(features), **params}
        run_id = _log_run(name, run_params, result, extras, model, x[:1000])
        results[name] = {**result, "run_id": run_id, "params": params, **extras}
        print(f"  {name:<14}PR-AUC {result['pr_auc']:.4f}  ({result['seconds']:.0f}s)")

    def gain(new: str, old: str) -> dict:
        return paired_pr_auc_gain(
            valid.y, scores[new], scores[old], valid.customers, cfg.bootstrap_samples, cfg.seed
        )

    comparisons = {
        "logistic_vs_rule": gain("logistic", "rule"),
        "xgboost_vs_logistic": gain("xgboost", "logistic"),
        "xgboost_mcc_vs_xgboost": gain("xgboost_mcc", "xgboost"),
        "xgboost_vs_lookup": gain("xgboost", "merchant_lookup"),
        "xgboost_mcc_vs_lookup": gain("xgboost_mcc", "merchant_lookup"),
    }
    without = float(valid.y[~easy].mean())
    return {
        "shortcut_rows": int(easy.sum()),
        "shortcut_frauds": int(valid.y[easy].sum()),
        "no_skill_without_shortcut_rows": without,
        "models": results,
        "pr_auc_gains": comparisons,
    }
