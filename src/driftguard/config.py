"""Load and check the YAML settings once, so mistakes fail early."""

import os
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

import yaml


@dataclass(frozen=True)
class SplitDates:
    warmup_start: datetime
    train_start: datetime
    valid_start: datetime
    stream_start: datetime
    stream_end: datetime

    def __post_init__(self) -> None:
        dates = list(vars(self).values())
        if any(a >= b for a, b in zip(dates, dates[1:], strict=False)):
            raise ValueError("Split dates must be strictly increasing")


@dataclass(frozen=True)
class Training:
    tune_start: datetime
    calibrate_start: datetime
    optuna_trials: int
    seed: int


@dataclass(frozen=True)
class Mlflow:
    tracking_uri: str
    artifact_dir: Path
    experiment: str


@dataclass(frozen=True)
class Serving:
    postgres_url: str
    redis_url: str
    model_uri: str
    host: str
    port: int
    workers: int
    api_url: str
    pushgateway: str
    engine: str


@dataclass(frozen=True)
class Streaming:
    kafka: str
    feast_url: str
    batch_size: int


@dataclass(frozen=True)
class Monitoring:
    drift_window_days: int
    performance_window_days: int
    psi_warning: float
    psi_alert: float
    min_rows: int
    min_frauds: int
    pr_auc_warning_drop: float
    pr_auc_alert_drop: float


@dataclass(frozen=True)
class Lifecycle:
    train_days: int
    holdout_customers: float
    calibration_frauds: int
    min_calibration_frauds: int
    min_days_between_training: int
    test_min_days: int
    test_max_days: int
    min_frauds: int
    min_cost_saving: float
    max_pr_auc_loss: float
    calibration_range: tuple[float, float]
    max_scoring_ms: float
    min_coverage: float
    poll_seconds: float


@dataclass(frozen=True)
class Experiment:
    seeds: list[int]
    schedule_days: int
    change_at: datetime
    gradual_days: int


@dataclass(frozen=True)
class Config:
    dataset_label: str
    raw_csv: Path
    processed_dir: Path
    reports_dir: Path
    split: SplitDates
    label_delay: timedelta
    false_alarm_cost: float
    missed_fraud_multiplier: float
    min_history: int
    max_fpr: float
    bootstrap_samples: int
    seed: int
    suspicious_pr_auc: float
    training: Training
    mlflow: Mlflow
    serving: Serving
    streaming: Streaming
    monitoring: Monitoring
    lifecycle: Lifecycle
    experiment: Experiment
    generated_rows: int = 0  # above 0, `setup` may create the raw file itself

    def __post_init__(self) -> None:
        if self.label_delay < timedelta(0):
            raise ValueError("Label delay cannot be negative")
        if self.false_alarm_cost < 0 or self.missed_fraud_multiplier < 0:
            raise ValueError("Costs cannot be negative")
        if self.min_history < 1:
            raise ValueError("min_history must be at least 1")
        if not 0 < self.max_fpr < 1:
            raise ValueError("max_fpr must be between 0 and 1")
        s, t = self.split, self.training
        if not s.train_start < t.tune_start < t.calibrate_start < s.valid_start:
            raise ValueError("tune_start and calibrate_start must fall in order inside train")


def _midnight(value: date) -> datetime:
    return datetime.combine(value, time.min)


def _read(path: Path) -> dict:
    """Read a settings file on top of the one it extends, if any."""
    own = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "extends" not in own:
        return own
    settings = _read(path.parent / own.pop("extends"))
    for key, value in own.items():
        settings[key] = {**settings[key], **value} if isinstance(value, dict) else value
    return settings


def load_config(path: Path) -> Config:
    raw = _read(path)

    def serving(name: str):
        usual = raw["serving"][name]
        return type(usual)(os.environ.get(f"DRIFTGUARD_{name.upper()}", usual))

    return Config(
        dataset_label=raw["dataset_label"],
        raw_csv=Path(raw["paths"]["raw_csv"]),
        processed_dir=Path(raw["paths"]["processed_dir"]),
        reports_dir=Path(raw["paths"]["reports_dir"]),
        split=SplitDates(**{k: _midnight(v) for k, v in raw["split"].items()}),
        label_delay=timedelta(days=raw["labels"]["delay_days"]),
        false_alarm_cost=raw["costs"]["false_alarm"],
        missed_fraud_multiplier=raw["costs"]["missed_fraud_multiplier"],
        min_history=raw["baseline"]["min_history"],
        training=Training(
            tune_start=_midnight(raw["training"]["tune_start"]),
            calibrate_start=_midnight(raw["training"]["calibrate_start"]),
            optuna_trials=raw["training"]["optuna_trials"],
            seed=raw["training"]["seed"],
        ),
        mlflow=Mlflow(
            tracking_uri=raw["mlflow"]["tracking_uri"],
            artifact_dir=Path(raw["mlflow"]["artifact_dir"]),
            experiment=raw["mlflow"]["experiment"],
        ),
        serving=Serving(
            postgres_url=serving("postgres_url"),
            redis_url=serving("redis_url"),
            model_uri=raw["serving"]["model_uri"],
            host=serving("host"),
            port=raw["serving"]["port"],
            workers=serving("workers"),
            api_url=serving("api_url"),
            pushgateway=serving("pushgateway"),
            engine=serving("engine"),
        ),
        streaming=Streaming(**raw["streaming"]),
        monitoring=Monitoring(**raw["monitoring"]),
        lifecycle=Lifecycle(**raw["lifecycle"]),
        experiment=Experiment(
            **{**raw["experiment"], "change_at": _midnight(raw["experiment"]["change_at"])}
        ),
        generated_rows=raw.get("generated_rows", 0),
        **raw["evaluation"],
    )
