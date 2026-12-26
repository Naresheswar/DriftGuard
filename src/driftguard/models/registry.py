"""Save and load model versions in MLflow.

MLflow stores the models. PostgreSQL's `deployments` table decides which one is live; the
`champion` alias follows it, so people browsing MLflow see the same answer.
"""

import mlflow
import numpy as np

from driftguard.config import Config
from driftguard.models.fraud_model import FraudModel
from driftguard.models.train import start_mlflow
from driftguard.serving.scorer import LoadedModel


def _name(cfg: Config) -> str:
    return cfg.serving.model_uri.removeprefix("models:/").split("@")[0]


def champion_version(cfg: Config) -> str:
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    alias = cfg.serving.model_uri.split("@")[1]
    return str(mlflow.MlflowClient().get_model_version_by_alias(_name(cfg), alias).version)


def load_version(cfg: Config, version: str) -> LoadedModel:
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    model = mlflow.sklearn.load_model(f"models:/{_name(cfg)}/{version}")
    return LoadedModel(model, version, cfg.serving.engine)


def set_alias(cfg: Config, alias: str, version: str) -> None:
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.MlflowClient().set_registered_model_alias(_name(cfg), alias, version)


def register_first(cfg: Config, run_id: str) -> str:
    """Make a model from `driftguard train` the first champion."""
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    version = str(mlflow.register_model(f"runs:/{run_id}/model", _name(cfg)).version)
    set_alias(cfg, "champion", version)
    return version


def has_champion(cfg: Config) -> bool:
    try:
        return bool(champion_version(cfg))
    except mlflow.exceptions.MlflowException:
        return False


def register(cfg: Config, model: FraudModel, sample: np.ndarray, facts: dict) -> str:
    start_mlflow(cfg)
    with mlflow.start_run(run_name="challenger"):
        mlflow.log_params({**facts, **model.scorer.params, "threshold": model.threshold_})
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="cloudpickle",
            input_example=sample[:2],
            registered_model_name=_name(cfg),
        )
    version = str(info.registered_model_version)
    reloaded = load_version(cfg, version).model
    if not np.array_equal(reloaded.predict_proba(sample), model.predict_proba(sample)):
        raise ValueError(f"Version {version}: scores changed after saving and loading")
    return version
