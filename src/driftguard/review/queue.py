"""Payments waiting for a person to look at, and what that person decided."""

from typing import Literal

import psycopg
from psycopg.rows import dict_row

Order = Literal["uncertain", "riskiest", "random"]

# "Uncertain" is not a score of 50%. Fraud is rare and missing it is costly, so payments are
# flagged from about 3%. The hard cases are the ones closest to that line, on either side.
ORDERS = {
    "uncertain": """abs(ln(greatest(p.score, 1e-9) / greatest(1 - p.score, 1e-9))
                      - ln(p.threshold / (1 - p.threshold)))""",
    "riskiest": "-p.score",
    "random": "md5(t.transaction_id::text)",  # mixed up, but the same on every page load
}
DAYS = 7  # after this the bank's own answer has arrived


class ReviewError(ValueError):
    """This payment cannot be reviewed."""


def waiting(conn: psycopg.Connection, order: Order, limit: int) -> list[dict]:
    """Recent payments without a result. The clock is the replay's, not this computer's."""
    with conn.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(
            f"""SELECT t.transaction_id, t.customer_id, t.event_time, t.amount, t.city, t.state,
                       t.channel, t.mcc, p.score, p.threshold, p.decision, p.reasons, p.features,
                       p.model_version
                FROM transactions t
                JOIN predictions p ON p.transaction_id = t.transaction_id AND p.role = 'current'
                LEFT JOIN labels l ON l.transaction_id = t.transaction_id
                WHERE l.transaction_id IS NULL AND p.threshold < 1
                  AND t.event_time > (SELECT max(event_time) FROM transactions)
                                     - make_interval(days => {DAYS})
                ORDER BY {ORDERS[order]}, t.transaction_id LIMIT %s""",
            (limit,),
        ).fetchall()


def counts(conn: psycopg.Connection) -> dict:
    fraud, honest = conn.execute(
        """SELECT count(*) FILTER (WHERE is_fraud), count(*) FILTER (WHERE NOT is_fraud)
           FROM reviews"""
    ).fetchone()
    return {"fraud": fraud, "honest": honest}


def decide(conn: psycopg.Connection, transaction_id: int, is_fraud: bool) -> None:
    """Save the decision and use it as a label until the bank's own answer arrives."""
    with conn.transaction():
        # Locking the payment makes two people deciding at once take turns.
        found = conn.execute(
            """SELECT t.event_time, l.source,
                      (SELECT max(event_time) FROM transactions) AS now
               FROM transactions t LEFT JOIN labels l USING (transaction_id)
               WHERE t.transaction_id = %s FOR UPDATE OF t""",
            (transaction_id,),
        ).fetchone()
        if found is None:
            raise ReviewError("Unknown payment")
        paid_at, source, now = found
        if source == "bank":
            raise ReviewError("The true result of this payment is already known")
        conn.execute(
            """INSERT INTO reviews (transaction_id, is_fraud) VALUES (%s, %s)
               ON CONFLICT (transaction_id)
               DO UPDATE SET is_fraud = EXCLUDED.is_fraud, reviewed_at = now()""",
            (transaction_id, is_fraud),
        )
        conn.execute(
            """INSERT INTO labels (transaction_id, is_fraud, event_time, available_at, source)
               VALUES (%s, %s, %s, %s, 'analyst')
               ON CONFLICT (transaction_id) DO UPDATE SET is_fraud = EXCLUDED.is_fraud""",
            (transaction_id, is_fraud, paid_at, now),
        )


def undo(conn: psycopg.Connection, transaction_id: int) -> None:
    with conn.transaction():
        conn.execute("DELETE FROM reviews WHERE transaction_id = %s", (transaction_id,))
        conn.execute(
            "DELETE FROM labels WHERE transaction_id = %s AND source = 'analyst'",
            (transaction_id,),
        )
