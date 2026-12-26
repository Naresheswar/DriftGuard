"""Keep the right models loaded, and switch without stopping the service."""

import logging
import os
import socket
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event, Thread

import psycopg
from psycopg_pool import ConnectionPool, PoolTimeout

from driftguard.lifecycle import deployment
from driftguard.serving.scorer import LoadedModel

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Live:
    """Replaced as a whole, so one request can never mix two states."""

    deployment_id: int
    current: LoadedModel
    silent: LoadedModel | None


class ModelKeeper:
    def __init__(
        self,
        pool: ConnectionPool,
        load: Callable[[str], LoadedModel],
        first: str,
        every: float,
        on_change: Callable[[Live], None],
    ):
        self.pool, self.load, self.every, self.on_change = pool, load, every, on_change
        self.loaded: dict[str, LoadedModel] = {}
        self.live: Live | None = None
        self.failed = False
        self.worker = f"{socket.gethostname()}:{os.getpid()}:{id(self)}"
        with pool.connection() as conn:
            deployment.ensure_started(conn, first)
        self.refresh()  # at startup a failure must be loud
        self._report()
        self.stopped = Event()
        self.thread = Thread(target=self._watch, daemon=True)

    def refresh(self) -> None:
        with self.pool.connection() as conn:
            wanted = deployment.current(conn)
        if self.live and wanted.id == self.live.deployment_id:
            return
        # Without the champion there is nothing to switch to, so an error here stops the change.
        ready = {wanted.champion: self._get(wanted.champion)}
        self.failed = False
        # The previous model stays in memory, so a rollback needs no loading.
        for version in (wanted.challenger, wanted.previous):
            if version:
                try:
                    ready[version] = self._get(version)
                except Exception:
                    # Not needed for real answers. An unscored challenger fails its test.
                    self.failed = True
                    log.exception("Could not load version %s", version)
        self.live = Live(wanted.id, ready[wanted.champion], ready.get(wanted.challenger))
        self.loaded = ready
        self.on_change(self.live)
        log.warning("Live model is now version %s", wanted.champion)

    def _report(self) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                """INSERT INTO service_workers (worker, deployment_id) VALUES (%s, %s)
                   ON CONFLICT (worker) DO UPDATE
                   SET deployment_id = EXCLUDED.deployment_id, seen_at = now()""",
                (self.worker, self.live.deployment_id),
            )

    def _get(self, version: str) -> LoadedModel:
        return self.loaded.get(version) or self.load(version)

    def _watch(self) -> None:
        while not self.stopped.wait(self.every):
            try:
                self.refresh()
                self._report()
            except (psycopg.OperationalError, PoolTimeout):
                log.warning("Cannot check for model changes; still using the same model")
            except Exception:
                # A model that will not load must not take down the one that works.
                self.failed = True
                log.exception("Could not switch models; still using the same model")

    def __enter__(self) -> "ModelKeeper":
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stopped.set()
        self.thread.join(timeout=10)
        try:
            with self.pool.connection(timeout=2) as conn:
                conn.execute("DELETE FROM service_workers WHERE worker = %s", (self.worker,))
        except (psycopg.OperationalError, PoolTimeout):
            pass  # an old row is ignored after 10 seconds anyway
