"""Prefect runs the checks in order, retries failures and records each run."""

import os
import subprocess
import sys
from pathlib import Path

# Must be set before Prefect is imported: keep its files here and send no usage data.
os.environ.setdefault("PREFECT_HOME", str(Path(".prefect").absolute()))
os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
os.environ.setdefault("DO_NOT_TRACK", "1")

import httpx  # noqa: E402
import psycopg  # noqa: E402
from prefect import flow, get_run_logger, task  # noqa: E402
from prefect.settings import PREFECT_API_URL, temporary_settings  # noqa: E402

from driftguard.config import Config, load_config  # noqa: E402
from driftguard.lifecycle import manage  # noqa: E402
from driftguard.monitoring import checks  # noqa: E402


def _connect(cfg: Config) -> psycopg.Connection:
    return psycopg.connect(cfg.serving.postgres_url, autocommit=True)


SERVER = "http://127.0.0.1:4200/api"


def start_server() -> None:
    """Run Prefect's own server, which holds the schedule and shows past runs."""
    subprocess.run(
        [sys.executable, "-m", "prefect", "server", "start", "--host", "127.0.0.1"], check=False
    )


def repeat(config: str, every: int) -> None:
    """Without a server Prefect would wait forever and run nothing, so check first."""
    try:
        httpx.get(f"{SERVER}/health", timeout=5).raise_for_status()
    except httpx.HTTPError as error:
        raise ValueError(
            "Repeating needs the Prefect server. Run `driftguard prefect` in another terminal."
        ) from error
    with temporary_settings({PREFECT_API_URL: SERVER}):
        monitoring.serve(name="scheduled", interval=every, parameters={"config": config})


@task(retries=2, retry_delay_seconds=5)
def release_labels(cfg: Config) -> int:
    with _connect(cfg) as conn:
        return checks.release_labels(conn, cfg.processed_dir / "labels.parquet", cfg)


@task(retries=2, retry_delay_seconds=5)
def check_drift(cfg: Config) -> list[dict]:
    with _connect(cfg) as conn:
        return checks.run_drift(conn, cfg)


@task(retries=2, retry_delay_seconds=5)
def check_performance(cfg: Config) -> list[dict]:
    with _connect(cfg) as conn:
        return checks.run_performance(conn, cfg)


@task
def manage_model(cfg: Config) -> str:
    """Judge a model being tested, or train one if the checks gave a reason to."""
    with _connect(cfg) as conn:
        return manage.step(conn, cfg)


@flow(name="monitoring")
def monitoring(config: str = "configs/base.yaml") -> dict:
    """Safe to run at any time: periods already reported are skipped."""
    log = get_run_logger()
    cfg = load_config(Path(config))
    released = release_labels(cfg)
    drift = check_drift(cfg)
    performance = check_performance(cfg)
    action = manage_model(cfg)
    log.info("%s labels released", released)
    for row in drift:
        if row["status"] in ("warning", "alert"):
            log.warning(
                "Drift %s: %s in week from %s (PSI %.3f). Investigate; the model is unchanged.",
                row["status"], row["feature"], row["window_start"].date(), row["psi"],
            )  # fmt: skip
    for row in performance:
        log.info(
            "Performance from %s: %s, %s frauds, %s alerts, cost $%.0f (never alerting: $%.0f)",
            row["window_start"].date(), row["status"], row["frauds"], row["alerts"],
            row["total_cost"], row["cost_if_never_alerting"],
        )  # fmt: skip
    log.info("Model: %s", action)
    return {
        "labels_released": released,
        "weeks_checked": len({r["window_start"] for r in drift}),
        "performance_periods_checked": len(performance),
        "model": action,
    }
