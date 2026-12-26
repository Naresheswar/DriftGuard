"""Score one transaction exactly once, however many times it is sent."""

import math
import time
from dataclasses import dataclass

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from redis import Redis

from driftguard.features.core import FEATURES, Transaction, compute, update
from driftguard.models.fraud_model import FraudModel
from driftguard.serving import store
from driftguard.serving.reasons import top_reasons
from driftguard.serving.schemas import ScoreRequest

LOCK_GROUP = 1  # keeps our lock numbers apart from any other use of advisory locks


class ConflictError(Exception):
    """The request contradicts something already saved."""


@dataclass
class LoadedModel:
    model: FraudModel
    version: str
    engine: str = "xgboost"  # or "onnx": the same model, checked to give the same scores

    def __post_init__(self) -> None:
        if not hasattr(self.model.scorer, "contributions"):
            raise ValueError("The live model must be able to explain its scores")
        # One row does not benefit from many threads; they only slow each other down.
        self.model.scorer.model_.get_booster().set_param({"nthread": 1})
        if self.engine == "onnx":
            from driftguard.models.onnx_model import checked, limit

            self._scores = checked(self.model).probability
            self._limit = limit(self.model.threshold_)
        elif self.engine == "xgboost":
            self._scores = lambda x: self.model.predict_proba(x)[:, 1]
            self._limit = self.model.threshold_
        else:
            raise ValueError(f"Unknown engine {self.engine!r}; use xgboost or onnx")

    def probability(self, values: tuple[float, ...]) -> float:
        everything = dict(zip(FEATURES, values, strict=True))
        x = [[everything[name] for name in self.model.scorer.features]]
        return float(self._scores(x)[0])

    def score(self, values: tuple[float, ...]) -> dict:
        return self.score_many([values], explain_all=True)[0]

    def flags(self, score: float) -> bool:
        return score >= self._limit

    def score_many(self, rows: list[tuple[float, ...]], explain_all: bool) -> list[dict]:
        """Explaining takes over 100 times as long as scoring, so a stream explains only flags."""
        rows = [dict(zip(FEATURES, map(float, values), strict=True)) for values in rows]
        used = self.model.scorer.features
        x = [[everything[name] for name in used] for everything in rows]
        scores = self._scores(x)
        flags = scores >= self._limit
        explain = [i for i, flag in enumerate(flags) if flag or explain_all]
        parts = {}
        if explain:
            found = self.model.scorer.contributions([x[i] for i in explain])[:, :-1]
            parts = dict(zip(explain, found, strict=True))
        return [
            {
                "score": float(scores[i]),
                "threshold": self.model.threshold_,
                "decision": "flag" if flags[i] else "allow",
                "reasons": top_reasons(
                    everything, dict(zip(used, map(float, parts[i]), strict=True))
                )
                if i in parts
                else [],
                "features": {k: None if math.isnan(v) else v for k, v in everything.items()},
            }
            for i, everything in enumerate(rows)
        ]


class Scorer:
    def __init__(self, pool: ConnectionPool, redis: Redis):
        self.pool, self.redis = pool, redis

    def score(
        self, request: ScoreRequest, loaded: LoadedModel
    ) -> tuple[dict, tuple[float, ...] | None]:
        """The answer, plus the features if this was a new transaction."""
        started = time.perf_counter()
        customer = request.customer_id
        with self.pool.connection() as conn:
            # Requests for one customer take turns; other customers are not held up.
            conn.execute("SELECT pg_advisory_lock(%s, %s)", (LOCK_GROUP, customer))
            try:
                return self._score_locked(conn, request, loaded, started)
            finally:
                # A broken connection has already released its locks.
                if not conn.broken:
                    conn.execute("SELECT pg_advisory_unlock(%s, %s)", (LOCK_GROUP, customer))

    def score_silently(
        self, transaction_id: int, values: tuple[float, ...], challenger: LoadedModel
    ) -> None:
        """Record what the challenger would have said. Nobody sees or acts on it."""
        started = time.perf_counter()
        score, threshold = challenger.probability(values), challenger.model.threshold_
        latency = (time.perf_counter() - started) * 1000
        with self.pool.connection() as conn:
            conn.execute(
                """INSERT INTO predictions (transaction_id, model_version, role, score,
                       threshold, decision, reasons, features, latency_ms)
                   VALUES (%s, %s, 'silent', %s, %s, %s, '[]', '{}', %s)
                   ON CONFLICT DO NOTHING""",
                (
                    transaction_id,
                    challenger.version,
                    score,
                    threshold,
                    "flag" if challenger.flags(score) else "allow",
                    latency,
                ),
            )

    def _score_locked(
        self, conn: psycopg.Connection, request: ScoreRequest, loaded: LoadedModel, started: float
    ) -> tuple[dict, tuple[float, ...] | None]:
        if saved := self._saved_answer(conn, request):
            return saved, None
        tx = Transaction(**request.model_dump(exclude={"transaction_id", "card_id"}))
        state = store.load(conn, self.redis, tx.customer_id)
        try:
            values = compute(state, tx)
        except ValueError as error:
            raise ConflictError(str(error)) from error
        result = loaded.score(values)
        update(state, tx)

        # Order matters. Deleting the Redis copy first means a crash at any later point
        # leaves it missing (and rebuilt from PostgreSQL), never quietly out of date.
        store.forget(self.redis, tx.customer_id)
        latency = (time.perf_counter() - started) * 1000
        try:
            self._write(conn, request, result, loaded.version, latency)
        except psycopg.errors.UniqueViolation as error:
            raise ConflictError("transaction_id is already used by another customer") from error
        store.save(self.redis, tx.customer_id, state)
        return self._answer(request.transaction_id, result, loaded.version, False), values

    def _saved_answer(self, conn: psycopg.Connection, request: ScoreRequest) -> dict | None:
        sent = request.model_dump()
        with conn.cursor(row_factory=dict_row) as cursor:
            row = cursor.execute(
                f"""SELECT {", ".join(f"t.{name}" for name in sent)},
                           p.score, p.threshold, p.decision, p.reasons, p.model_version
                    FROM transactions t JOIN predictions p USING (transaction_id)
                    WHERE t.transaction_id = %s AND p.role = 'current'""",
                (request.transaction_id,),
            ).fetchone()
        if row is None:
            return None
        if any(row[name] != value for name, value in sent.items()):
            raise ConflictError("transaction_id was already used with different details")
        return self._answer(request.transaction_id, row, row["model_version"], True)

    def _write(
        self,
        conn: psycopg.Connection,
        request: ScoreRequest,
        result: dict,
        version: str,
        latency: float,
    ) -> None:
        sent = request.model_dump()
        with conn.transaction():  # both rows are saved, or neither
            conn.execute(
                f"INSERT INTO transactions ({', '.join(sent)}) "
                f"VALUES ({', '.join(['%s'] * len(sent))})",
                list(sent.values()),
            )
            conn.execute(
                """INSERT INTO predictions (transaction_id, model_version, role, score,
                       threshold, decision, reasons, features, latency_ms)
                   VALUES (%s, %s, 'current', %s, %s, %s, %s, %s, %s)""",
                (
                    request.transaction_id,
                    version,
                    result["score"],
                    result["threshold"],
                    result["decision"],
                    Jsonb(result["reasons"]),
                    Jsonb(result["features"]),
                    latency,
                ),
            )

    @staticmethod
    def _answer(transaction_id: int, result: dict, version: str, repeated: bool) -> dict:
        keys = ("score", "decision", "threshold", "reasons")
        return {
            "transaction_id": transaction_id,
            **{k: result[k] for k in keys},
            "model_version": version,
            "repeated": repeated,
        }
