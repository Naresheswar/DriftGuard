"""Service health numbers for Prometheus.

Prometheus stamps everything with the real current time, so it only gets facts about the
service itself. Drift and accuracy belong to simulated 2017 dates and stay in PostgreSQL.
"""

import logging
from multiprocessing import current_process
from threading import Event, Thread

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    delete_from_gateway,
    push_to_gateway,
)

log = logging.getLogger(__name__)
JOB = "driftguard-api"
SECONDS = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1, 5)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.seconds = Histogram(
            "driftguard_request_seconds", "Time to answer /score", ["status"],
            buckets=SECONDS, registry=self.registry,
        )  # fmt: skip
        self.decisions = Counter(
            "driftguard_decisions", "New decisions", ["decision"], registry=self.registry
        )
        self.repeated = Counter(
            "driftguard_repeated_requests", "Saved answers returned", registry=self.registry
        )
        self.silent_failures = Counter(
            "driftguard_silent_failures", "Challenger errors", registry=self.registry
        )
        self.model = Gauge(
            "driftguard_model_info", "Live model version", ["version"], registry=self.registry
        )

    def record(self, answer: dict) -> None:
        if answer["repeated"]:
            self.repeated.inc()
        else:
            self.decisions.labels(answer["decision"]).inc()


class Pusher:
    """Send metrics every few seconds.

    Prometheus normally collects them itself from /metrics. Here it runs inside WSL and cannot
    reach a service on Windows, so the service sends them to a Pushgateway instead.
    """

    def __init__(self, metrics: Metrics, address: str, every: float = 5):
        self.metrics, self.address, self.every = metrics, address, every
        # Each worker process counts its own requests; the dashboards add them up.
        self.key = {"instance": current_process().name}
        self.stopped = Event()
        self.thread = Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        working = True
        while not self.stopped.wait(self.every):
            try:
                push_to_gateway(self.address, JOB, self.metrics.registry, self.key, timeout=3)
                working = True
            except OSError:
                if working:  # say it once, and never disturb scoring
                    log.warning("Cannot send metrics to %s", self.address)
                working = False

    def __enter__(self) -> "Pusher":
        if self.address:
            self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stopped.set()
        if self.address:
            self.thread.join(timeout=5)
            try:
                delete_from_gateway(self.address, JOB, self.key, timeout=3)
            except OSError:
                pass
