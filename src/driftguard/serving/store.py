"""Customer history: PostgreSQL holds the truth, Redis holds a fast copy."""

import logging
import zlib
from importlib.resources import files

import psycopg
from redis import Redis, RedisError

from driftguard.features.core import CustomerState, Transaction, update

log = logging.getLogger(__name__)
KEY = "driftguard:customer:"
COLUMNS = ", ".join(Transaction._fields)


def create_tables(conn: psycopg.Connection) -> None:
    conn.execute(files("driftguard.serving").joinpath("schema.sql").read_text(encoding="utf-8"))


def rebuild(conn: psycopg.Connection, customer_id: int) -> CustomerState:
    """Recreate a customer's history from the snapshot plus every saved transaction."""
    row = conn.execute(
        "SELECT state FROM customer_snapshots WHERE customer_id = %s", (customer_id,)
    ).fetchone()
    state = CustomerState.from_json(row[0]) if row else CustomerState()
    later = conn.execute(
        f"SELECT {COLUMNS} FROM transactions WHERE customer_id = %s ORDER BY sequence",
        (customer_id,),
    )
    for saved in later:
        update(state, Transaction._make(saved))
    return state


def load(conn: psycopg.Connection, redis: Redis, customer_id: int) -> CustomerState:
    saved = redis.get(f"{KEY}{customer_id}")
    if saved is None:
        return rebuild(conn, customer_id)
    return CustomerState.from_json(zlib.decompress(saved).decode())


def forget(redis: Redis, customer_id: int) -> None:
    redis.delete(f"{KEY}{customer_id}")


def save(redis: Redis, customer_id: int, state: CustomerState) -> None:
    try:
        # Compressed because values over about 6 KB took ~50 ms to store from Windows into WSL.
        redis.set(f"{KEY}{customer_id}", zlib.compress(state.to_json().encode(), level=1))
    except RedisError:
        # Safe to continue: the old copy is already deleted, so the next request rebuilds.
        log.warning("Could not save customer history to Redis; it will be rebuilt")
