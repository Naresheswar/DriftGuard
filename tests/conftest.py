import os
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import psycopg
import pytest
from fake_data import fake_raw
from fastapi.testclient import TestClient
from psycopg.conninfo import make_conninfo
from redis import Redis

from driftguard.config import SplitDates, load_config
from driftguard.data.load import clean, write_window
from driftguard.evaluation.metrics import Costs
from driftguard.features.batch import build_features
from driftguard.features.core import FEATURES
from driftguard.models.fraud_model import FraudModel, XgboostScorer
from driftguard.serving.app import create_app
from driftguard.serving.scorer import LoadedModel
from driftguard.streaming import replay as replayer

DELAY = timedelta(days=7)


@pytest.fixture(scope="session")
def split() -> SplitDates:
    return SplitDates(*[datetime(2020, m, 1) for m in (1, 3, 7, 9, 12)])


@pytest.fixture(scope="session")
def raw() -> pl.DataFrame:
    return fake_raw(6000, 20, seed=1, start="2019-12-01", end="2020-12-31")


@pytest.fixture(scope="session")
def cleaned(raw) -> pl.LazyFrame:
    text = raw.with_columns(pl.all().cast(pl.String)).with_row_index("transaction_id")
    return clean(text.lazy())


@pytest.fixture(scope="session")
def prepared(cleaned, split, tmp_path_factory) -> tuple[pl.DataFrame, pl.DataFrame]:
    paths = write_window(cleaned, split, DELAY, tmp_path_factory.mktemp("processed"))
    return pl.read_parquet(paths[0]), pl.read_parquet(paths[1])


TEST_DB = "driftguard_test"


@pytest.fixture(scope="session")
def cfg(split, tmp_path_factory):
    base = load_config(Path("configs/base.yaml"))
    try:
        with psycopg.connect(base.serving.postgres_url, autocommit=True, connect_timeout=3) as c:
            c.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
            c.execute(f"CREATE DATABASE {TEST_DB}")
    except psycopg.OperationalError:
        if os.environ.get("DRIFTGUARD_REQUIRE_SERVICES"):
            raise
        pytest.skip("PostgreSQL is not running (start it with docker compose up)")
    serving = replace(
        base.serving,
        postgres_url=make_conninfo(base.serving.postgres_url, dbname=TEST_DB),
        pushgateway="",
        redis_url=base.serving.redis_url.rsplit("/", 1)[0] + "/1",
    )
    training = replace(
        base.training, tune_start=datetime(2020, 4, 1), calibrate_start=datetime(2020, 5, 15)
    )
    folder = tmp_path_factory.mktemp("mlflow")  # tests must never touch the real registry
    mlflow = replace(
        base.mlflow,
        tracking_uri=f"sqlite:///{(folder / 'mlflow.db').as_posix()}",
        artifact_dir=folder / "artifacts",
    )
    lifecycle = replace(base.lifecycle, poll_seconds=0.05)
    return replace(
        base, split=split, training=training, serving=serving, mlflow=mlflow, lifecycle=lifecycle
    )


@pytest.fixture(scope="session")
def loaded(prepared):
    transactions, labels = prepared
    x, y = build_features(transactions).select(FEATURES).to_numpy(), labels["is_fraud"].to_numpy()
    model = FraudModel(XgboostScorer(FEATURES, {"n_estimators": 20, "max_depth": 3}))
    model.fit(x, y).calibrate(x, y, transactions["amount"].to_numpy(), Costs(5, 1))
    return LoadedModel(model, "test-1")


@pytest.fixture
def redis(cfg):
    client = Redis.from_url(cfg.serving.redis_url)
    yield client
    client.close()


@pytest.fixture
def fresh(cfg, prepared, redis):
    """Databases as they are when the stream begins, with no model chosen yet."""
    replayer.seed(cfg, prepared[0], redis, reset=True)
    with psycopg.connect(cfg.serving.postgres_url) as conn:
        conn.execute("TRUNCATE deployments")


@pytest.fixture
def client(cfg, loaded, fresh):
    with TestClient(create_app(cfg, {"test-1": loaded})) as client:
        yield client


@pytest.fixture
def db(cfg):
    with psycopg.connect(cfg.serving.postgres_url, autocommit=True) as conn:
        yield conn
