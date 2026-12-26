"""Which model is live, which is being tested, and how it got there.

Each change adds one row and never edits an old one, so the last row is the current state and
the table is the full history. One row holds everything, so no change can be half done.
"""

import time
from dataclasses import dataclass
from datetime import datetime

import psycopg
from psycopg.types.json import Jsonb

LOCK_GROUP = 2


@dataclass(frozen=True)
class Deployment:
    id: int
    event: str
    champion: str
    previous: str | None  # where a rollback would go
    challenger: str | None  # scoring silently
    test_start: datetime | None
    stream_time: datetime | None


def current(conn: psycopg.Connection) -> Deployment | None:
    row = conn.execute(
        """SELECT id, event, champion, previous, challenger, test_start, stream_time
           FROM deployments ORDER BY id DESC LIMIT 1"""
    ).fetchone()
    return Deployment(*row) if row else None


def record(
    conn: psycopg.Connection,
    based_on: Deployment | None,
    event: str,
    champion: str,
    previous: str | None,
    challenger: str | None = None,
    test_start: datetime | None = None,
    details: dict | None = None,
) -> Deployment:
    """Add a change, unless someone else changed things since `based_on` was read."""
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s, 0)", (LOCK_GROUP,))
        latest = current(conn)
        if (latest and latest.id) != (based_on and based_on.id):
            raise ValueError("The deployment changed in the meantime; nothing was done")
        conn.execute(
            """INSERT INTO deployments
                   (event, champion, previous, challenger, test_start, stream_time, details)
               VALUES (%s, %s, %s, %s, %s, (SELECT now FROM stream_clock), %s)""",
            (event, champion, previous, challenger, test_start, Jsonb(details or {})),
        )
        return current(conn)


def ensure_started(conn: psycopg.Connection, champion: str) -> Deployment:
    with conn.transaction():
        # Several service processes start at the same moment; only the first may record this.
        conn.execute("SELECT pg_advisory_xact_lock(%s, 0)", (LOCK_GROUP,))
        return current(conn) or record(conn, None, "initial", champion, None)


def workers_ready(conn: psycopg.Connection, deployment_id: int) -> tuple[int, int]:
    """How many running service processes use this deployment, and how many run in total."""
    return conn.execute(
        """SELECT count(*) FILTER (WHERE deployment_id >= %s), count(*)
           FROM service_workers WHERE seen_at > now() - interval '10 seconds'""",
        (deployment_id,),
    ).fetchone()


def wait_for_workers(conn: psycopg.Connection, deployment_id: int, seconds: float = 60) -> int:
    """Wait until every running service process uses this deployment. Returns how many run."""
    deadline = time.monotonic() + seconds
    while True:
        ready, running = workers_ready(conn, deployment_id)
        if ready == running:
            return running
        if time.monotonic() > deadline:
            raise ValueError(
                f"Recorded, but only {ready} of {running} service processes changed. "
                "Restart the service."
            )
        time.sleep(0.1)


def rollback(conn: psycopg.Connection) -> Deployment:
    now = current(conn)
    if now is None or now.previous is None:
        raise ValueError("There is no earlier model to go back to")
    # `previous` becomes empty: a second rollback must not bring the bad model back.
    return record(conn, now, "rolled back", now.previous, None, details={"removed": now.champion})
