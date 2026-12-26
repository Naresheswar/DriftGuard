"""The HTTP service. Interactive documentation is at /docs."""

import logging
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import BackgroundTasks, FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from psycopg_pool import ConnectionPool, PoolTimeout
from redis import Redis, RedisError

from driftguard.config import Config, load_config
from driftguard.models.registry import champion_version, load_version
from driftguard.review.routes import router as review_router
from driftguard.serving.metrics import Metrics, Pusher
from driftguard.serving.models import Live, ModelKeeper
from driftguard.serving.schemas import ScoreRequest, ScoreResponse
from driftguard.serving.scorer import ConflictError, LoadedModel, Scorer
from driftguard.serving.store import create_tables

log = logging.getLogger(__name__)


def from_environment() -> FastAPI:
    """Each worker process builds its own app, so it needs the settings file again."""
    return create_app(load_config(Path(os.environ["DRIFTGUARD_CONFIG"])))


def create_app(cfg: Config, models: dict[str, LoadedModel] | None = None) -> FastAPI:
    """`models` replaces MLflow in tests; its first entry is the starting champion."""
    metrics = Metrics()

    def load(version: str) -> LoadedModel:
        return load_version(cfg, version) if models is None else models[version]

    def show_model(live: Live) -> None:
        metrics.model.clear()
        metrics.model.labels(live.current.version).set(1)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        first = next(iter(models)) if models else champion_version(cfg)
        redis = Redis.from_url(cfg.serving.redis_url, socket_timeout=2, socket_connect_timeout=2)
        with ConnectionPool(
            cfg.serving.postgres_url,
            min_size=4,
            max_size=16,  # per process; PostgreSQL allows 100 in total
            timeout=5,
            kwargs={"autocommit": True, "connect_timeout": 5},
        ) as pool:
            pool.wait(timeout=10)
            with pool.connection() as conn:
                create_tables(conn)
            app.state.scorer = Scorer(pool, redis)
            app.state.keeper = ModelKeeper(
                pool, load, first, cfg.lifecycle.poll_seconds, show_model
            )
            with app.state.keeper, Pusher(metrics, cfg.serving.pushgateway):
                yield
        redis.close()

    app = FastAPI(title="DriftGuard", lifespan=lifespan)
    app.include_router(review_router)

    @app.middleware("http")
    async def measure(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.url.path != "/score":
            return await call_next(request)
        started, status = time.perf_counter(), 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            metrics.seconds.labels(str(status)).observe(time.perf_counter() - started)

    @app.exception_handler(ConflictError)
    def conflict(_: Request, error: ConflictError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.exception_handler(psycopg.OperationalError)
    @app.exception_handler(PoolTimeout)
    @app.exception_handler(RedisError)
    def unavailable(_: Request, error: Exception) -> JSONResponse:
        log.error("Storage problem: %s", type(error).__name__)
        # Retrying is safe because a transaction is only ever scored once.
        return JSONResponse(
            {"detail": "Storage unavailable, please retry"}, 503, headers={"Retry-After": "1"}
        )

    # Plain `def` on purpose: FastAPI runs it in a thread, so slow storage blocks nobody else.
    @app.post("/score", response_model=ScoreResponse)
    def score(request: ScoreRequest, later: BackgroundTasks) -> dict:
        live: Live = app.state.keeper.live  # read once: it may change during this request
        answer, values = app.state.scorer.score(request, live.current)
        metrics.record(answer)
        if live.silent and values is not None:
            # Runs after the answer is sent, so it cannot slow or break a real decision.
            later.add_task(score_silently, request.transaction_id, values, live.silent)
        return answer

    def score_silently(
        transaction_id: int, values: tuple[float, ...], challenger: LoadedModel
    ) -> None:
        try:
            app.state.scorer.score_silently(transaction_id, values, challenger)
        except Exception:
            metrics.silent_failures.inc()
            log.exception("The challenger failed to score a transaction")

    @app.get("/metrics")
    def expose_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/health")
    def health() -> dict:
        """Ready only if the model is loaded and both stores answer."""
        scorer: Scorer = app.state.scorer
        with scorer.pool.connection() as conn:
            conn.execute("SELECT 1")
        scorer.redis.ping()
        keeper: ModelKeeper = app.state.keeper
        return {
            "status": "model change failed" if keeper.failed else "ok",
            "model_version": keeper.live.current.version,
            "silent_version": keeper.live.silent and keeper.live.silent.version,
        }

    return app
