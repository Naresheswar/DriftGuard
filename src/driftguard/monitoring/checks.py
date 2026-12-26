"""Run the checks that are due, using what PostgreSQL holds.

Nothing here can change the live model. Strong drift or bad results can start a retraining;
only the promotion rules in `lifecycle` may replace a model.
"""

from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import psycopg
from psycopg.types.json import Jsonb
from sklearn.metrics import average_precision_score

from driftguard.config import Config
from driftguard.evaluation.metrics import Costs
from driftguard.features.core import FEATURES
from driftguard.monitoring.drift import build_profile, check_drift
from driftguard.monitoring.performance import check_performance
from driftguard.serving.scorer import LoadedModel


def read_clock(conn: psycopg.Connection) -> datetime:
    row = conn.execute("SELECT now FROM stream_clock").fetchone()
    if row is None:
        raise ValueError("Nothing has been replayed yet. Run `driftguard replay` first.")
    return row[0]


def advance_clock(conn: psycopg.Connection, moment: datetime) -> None:
    """Simulated time only moves forward."""
    conn.execute(
        """INSERT INTO stream_clock (now) VALUES (%s) ON CONFLICT (only_row)
           DO UPDATE SET now = GREATEST(stream_clock.now, EXCLUDED.now)""",
        (moment,),
    )


def release_labels(conn: psycopg.Connection, labels_file: Path, cfg: Config) -> int:
    """Copy in labels whose delay has passed. The file plays the part of the outside world."""
    due = read_clock(conn) - cfg.label_delay
    oldest = conn.execute(
        """SELECT min(t.event_time) FROM transactions t
           LEFT JOIN labels l USING (transaction_id)
           WHERE l.transaction_id IS NULL OR l.source = 'analyst'"""
    ).fetchone()[0]
    if oldest is None or oldest > due:
        return 0
    rows = (
        pl.scan_parquet(labels_file)
        .filter(pl.col("event_time").is_between(oldest, due))
        .select("transaction_id", "is_fraud", "event_time")
        .collect()
    )
    with conn.transaction():
        conn.execute("CREATE TEMP TABLE incoming (LIKE labels) ON COMMIT DROP")
        conn.execute("ALTER TABLE incoming ALTER available_at DROP NOT NULL")
        conn.execute("ALTER TABLE incoming ALTER source DROP NOT NULL")
        with conn.cursor().copy(
            "COPY incoming (transaction_id, is_fraud, event_time) FROM STDIN"
        ) as copy:
            for row in rows.iter_rows():
                copy.write_row(row)
        # Only for transactions we actually scored.
        return conn.execute(
            """INSERT INTO labels (transaction_id, is_fraud, event_time, available_at)
               SELECT i.transaction_id, i.is_fraud, i.event_time, i.event_time + %s
               FROM incoming i JOIN transactions USING (transaction_id)
               ON CONFLICT (transaction_id) DO UPDATE  -- the true result replaces an analyst's
               SET is_fraud = EXCLUDED.is_fraud, available_at = EXCLUDED.available_at,
                   source = 'bank'
               WHERE labels.source = 'analyst'""",
            (cfg.label_delay,),
        ).rowcount


def make_reference(
    conn: psycopg.Connection, loaded: LoadedModel, features: pl.DataFrame, y: np.ndarray
) -> dict:
    """Describe the validation period, which the model never trained on."""
    score = loaded.model.predict_proba(features.select(loaded.model.scorer.features).to_numpy())[
        :, 1
    ]
    columns = {name: features[name].to_numpy() for name in FEATURES} | {"score": score}
    profile = {
        "bins": build_profile(columns),
        "pr_auc": float(average_precision_score(y, score)),
        "rows": len(y),
    }
    conn.execute(
        """INSERT INTO reference_profiles VALUES (%s, %s)
           ON CONFLICT (model_version) DO UPDATE SET profile = EXCLUDED.profile""",
        (loaded.version, Jsonb(profile)),
    )
    return profile


def _windows(start: datetime, end: datetime, days: int) -> Iterator[tuple[datetime, datetime]]:
    """Whole windows only, side by side from the start of the stream."""
    step = timedelta(days=days)
    while start + step <= end:
        yield start, start + step
        start += step


def _references(conn: psycopg.Connection) -> dict[str, dict]:
    found = dict(conn.execute("SELECT model_version, profile FROM reference_profiles").fetchall())
    served = {
        v
        for (v,) in conn.execute(
            "SELECT DISTINCT model_version FROM predictions WHERE role = 'current'"
        )
    }
    # A live model without a reference would go unwatched, so refuse to carry on quietly.
    if missing := served - found.keys():
        raise ValueError(
            f"No reference for model version {', '.join(sorted(missing))}. "
            "Run `driftguard reference` first."
        )
    return found


def _reported(conn: psycopg.Connection, table: str) -> set[tuple[datetime, str]]:
    return set(conn.execute(f"SELECT DISTINCT window_start, model_version FROM {table}"))


def _insert(conn: psycopg.Connection, table: str, row: dict) -> None:
    conn.execute(
        f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join(['%s'] * len(row))})",
        list(row.values()),
    )


def run_drift(conn: psycopg.Connection, cfg: Config) -> list[dict]:
    """PSI for every finished week not yet reported. Needs no labels, so it is quick to warn."""
    limits, done, written = cfg.monitoring, _reported(conn, "drift_reports"), []
    references = _references(conn)
    for start, end in _windows(cfg.split.stream_start, read_clock(conn), limits.drift_window_days):
        for version, profile in references.items():
            if (start, version) in done:
                continue
            rows = conn.execute(
                """SELECT p.features, p.score FROM predictions p
                   JOIN transactions t USING (transaction_id)
                   WHERE p.role = 'current' AND p.model_version = %s
                     AND t.event_time >= %s AND t.event_time < %s""",
                (version, start, end),
            ).fetchall()
            if not rows:
                continue
            columns = {
                name: np.array([f[name] for f, _ in rows], dtype=float)  # null becomes NaN
                for name in FEATURES
            } | {"score": np.array([s for _, s in rows])}
            results = check_drift(
                profile["bins"], columns, limits.psi_warning, limits.psi_alert, limits.min_rows
            )
            with conn.transaction():
                for result in results:
                    row = {
                        "window_start": start,
                        "window_end": end,
                        "model_version": version,
                        "row_count": len(rows),
                        **result,
                    }
                    _insert(conn, "drift_reports", row)
                    written.append(row)
    return written


def run_performance(conn: psycopg.Connection, cfg: Config) -> list[dict]:
    """Real results for every period whose labels have all arrived."""
    limits, done, written = cfg.monitoring, _reported(conn, "performance_reports"), []
    references = _references(conn)
    costs = Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier)
    complete = read_clock(conn) - cfg.label_delay
    for start, end in _windows(cfg.split.stream_start, complete, limits.performance_window_days):
        for version, profile in references.items():
            if (start, version) in done:
                continue
            rows = conn.execute(
                """SELECT l.is_fraud, p.score, p.decision = 'flag', t.amount
                   FROM predictions p JOIN transactions t USING (transaction_id)
                   LEFT JOIN labels l USING (transaction_id)
                   WHERE p.role = 'current' AND p.model_version = %s
                     AND t.event_time >= %s AND t.event_time < %s""",
                (version, start, end),
            ).fetchall()
            if not rows:
                continue
            y, score, flagged, amounts = (list(c) for c in zip(*rows, strict=True))
            if None in y:
                raise ValueError(f"Labels are missing for the period starting {start:%Y-%m-%d}")
            result = check_performance(
                np.array(y),
                np.array(score),
                np.array(flagged),
                np.array(amounts),
                profile["pr_auc"],
                costs,
                cfg.max_fpr,
                limits,
            )
            row = {
                "window_start": start,
                "window_end": end,
                "model_version": version,
                **result,
            }
            _insert(conn, "performance_reports", row)
            written.append(row)
    return written
