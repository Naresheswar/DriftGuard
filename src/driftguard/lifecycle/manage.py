"""The live process: retrain when there is a reason, test silently, then promote or reject."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import psycopg

from driftguard.config import Config
from driftguard.data.load import ORDER
from driftguard.evaluation.metrics import Costs
from driftguard.features.core import FEATURES
from driftguard.lifecycle import deployment
from driftguard.lifecycle.deployment import Deployment
from driftguard.lifecycle.retrain import fit_challenger
from driftguard.lifecycle.rules import Paired, judge, test_period
from driftguard.models.registry import load_version, register, set_alias
from driftguard.monitoring.checks import make_reference, read_clock

COLUMNS = ["transaction_id", "customer_id", "event_time", *FEATURES, "is_fraud"]


def stream_rows(conn: psycopg.Connection, start: datetime, end: datetime) -> pl.DataFrame:
    """Labelled live transactions, with the exact features that were used to score them."""
    rows = conn.execute(
        """SELECT t.transaction_id, t.customer_id, t.event_time, p.features, l.is_fraud
           FROM transactions t
           JOIN predictions p ON p.transaction_id = t.transaction_id AND p.role = 'current'
           JOIN labels l ON l.transaction_id = t.transaction_id
           WHERE t.event_time >= %s AND t.event_time < %s""",
        (start, end),
    ).fetchall()
    ids, customers, times, features, frauds = zip(*rows, strict=True) if rows else [()] * 5
    data = {
        "transaction_id": pl.Series(ids, dtype=pl.Int64),
        "customer_id": pl.Series(customers, dtype=pl.Int32),
        "event_time": pl.Series(times, dtype=pl.Datetime("us")),
        **{f: pl.Series(np.array([row[f] for row in features], dtype=float)) for f in FEATURES},
        "is_fraud": pl.Series(frauds, dtype=pl.Boolean),
    }
    return pl.DataFrame(data).sort(ORDER)


def known_rows(conn: psycopg.Connection, cfg: Config, now: datetime) -> pl.DataFrame:
    """Everything whose true result was known at `now`: history, then the live stream."""
    start, end = now - timedelta(days=cfg.lifecycle.train_days), now - cfg.label_delay
    before = pl.col("event_time").is_between(start, min(end, cfg.split.stream_start), closed="left")
    folder = cfg.processed_dir
    history = (
        pl.scan_parquet(folder / "transactions.parquet")
        .filter(before)
        .select("transaction_id", "customer_id", "event_time")
        .join(pl.scan_parquet(folder / "features.parquet"), on="transaction_id")
        .join(
            pl.scan_parquet(folder / "labels.parquet").select("transaction_id", "is_fraud"),
            on="transaction_id",
        )
        .select(COLUMNS)
        .collect()
    )
    return pl.concat([history, stream_rows(conn, cfg.split.stream_start, end)]).sort(ORDER)


def retrain(conn: psycopg.Connection, cfg: Config, reason: str) -> Deployment:
    now = deployment.current(conn)
    if now is None:
        raise ValueError("No model is live yet. Run `driftguard serve` first.")
    if now.challenger:
        raise ValueError(f"Version {now.challenger} is already being tested")
    clock = read_clock(conn)
    rows = known_rows(conn, cfg, clock)
    champion = load_version(cfg, now.champion)
    # Anything labelled after this moment comes from the review page.
    reviewed = stream_rows(conn, clock - cfg.label_delay, datetime.max)
    model = fit_challenger(rows, champion.model.scorer, cfg, reviewed)
    version = register(
        cfg,
        model,
        rows.select(champion.model.scorer.features).head(1000).to_numpy(),
        {
            "reason": reason,
            "trained_at_stream_time": str(clock),
            "rows": rows.height,
            "frauds": int(rows["is_fraud"].sum()),
            "reviewed_rows": reviewed.height,
            "first_event": str(rows["event_time"].min()),
            "last_event": str(rows["event_time"].max()),
            "replaces": now.champion,
        },
    )
    # The test covers only transactions that arrive after this moment.
    latest = conn.execute("SELECT max(event_time) FROM transactions").fetchone()[0]
    started = deployment.record(
        conn,
        now,
        "testing",
        now.champion,
        now.previous,
        challenger=version,
        test_start=max(clock, latest),
        details={"reason": reason, "frauds": int(rows["is_fraud"].sum()), "rows": rows.height},
    )
    # Transactions that arrive while the model is still loading would count as not scored.
    deployment.wait_for_workers(conn, started.id)
    return started


def _pairs(conn: psycopg.Connection, now: Deployment, end: datetime) -> tuple[Paired, float, float]:
    rows = conn.execute(
        """SELECT l.is_fraud, t.amount, t.customer_id, s.score, s.decision = 'flag',
                  c.score, c.decision = 'flag', s.latency_ms
           FROM transactions t
           JOIN predictions c ON c.transaction_id = t.transaction_id AND c.role = 'current'
           JOIN labels l ON l.transaction_id = t.transaction_id
           LEFT JOIN predictions s ON s.transaction_id = t.transaction_id
               AND s.role = 'silent' AND s.model_version = %s
           WHERE t.event_time > %s AND t.event_time <= %s""",
        (now.challenger, now.test_start, end),
    ).fetchall()
    both = [r for r in rows if r[3] is not None]
    if not both:
        return Paired(*[np.array([])] * 7), 0.0, 0.0
    *columns, times = (np.array(c) for c in zip(*both, strict=True))
    return Paired(*columns), len(both) / len(rows), float(np.percentile(times, 95))


def judge_challenger(conn: psycopg.Connection, cfg: Config) -> Deployment | None:
    """Decide once there is enough evidence. Returns None while the test must go on."""
    now, limits = deployment.current(conn), cfg.lifecycle
    if now is None or now.challenger is None:
        return None
    complete = read_clock(conn) - cfg.label_delay
    days = (complete - now.test_start).days
    if days < limits.test_min_days:
        return None
    counts = dict(
        conn.execute(
            """SELECT floor(extract(epoch FROM event_time - %s) / 86400)::int, count(*)
               FROM labels WHERE is_fraud AND event_time > %s GROUP BY 1""",
            (now.test_start, now.test_start),
        ).fetchall()
    )
    length = test_period([counts.get(d, 0) for d in range(days)], limits)
    if length is None:
        if days < limits.test_max_days:
            return None
        found = sum(counts.get(d, 0) for d in range(limits.test_max_days))
        why = f"only {found} frauds in {limits.test_max_days} days; {limits.min_frauds} needed"
        return deployment.record(
            conn, now, "rejected", now.champion, now.previous,
            details={"version": now.challenger, "reason": why},
        )  # fmt: skip
    end = now.test_start + timedelta(days=length)
    pairs, coverage, speed = _pairs(conn, now, end)
    if coverage < limits.min_coverage or not pairs.y.any():
        result = {"passed": False, "reason": f"only {coverage:.1%} of transactions were scored"}
    else:
        costs = Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier)
        result = judge(pairs, coverage, speed, costs, limits, cfg.seed)
    details = {"version": now.challenger, "test_days": length, **result}
    if not result["passed"]:
        return deployment.record(conn, now, "rejected", now.champion, now.previous, details=details)
    rows = stream_rows(conn, now.test_start, end)
    with conn.transaction():
        # Drift checks need to know what is normal for the new model before it goes live.
        make_reference(conn, load_version(cfg, now.challenger), rows, rows["is_fraud"].to_numpy())
        done = deployment.record(
            conn, now, "promoted", now.challenger, now.champion, details=details
        )
    set_alias(cfg, "champion", done.champion)
    return done


def reason_to_retrain(conn: psycopg.Connection, cfg: Config) -> str | None:
    """Bad results or strong drift since the last training. Both only start a test."""
    since = conn.execute(
        "SELECT max(stream_time) FROM deployments WHERE event = 'testing'"
    ).fetchone()[0]
    since = since or cfg.split.stream_start
    wait = timedelta(days=cfg.lifecycle.min_days_between_training)
    if since > cfg.split.stream_start and read_clock(conn) < since + wait:
        return None
    champion = deployment.current(conn).champion
    bad = conn.execute(
        """SELECT window_start::date FROM performance_reports
           WHERE status = 'alert' AND window_end > %s AND model_version = %s
           ORDER BY window_start DESC LIMIT 1""",
        (since, champion),
    ).fetchone()
    if bad:
        return f"performance alert for the period from {bad[0]}"
    drift = conn.execute(
        """SELECT feature, window_start::date FROM drift_reports
           WHERE status = 'alert' AND window_end > %s AND model_version = %s
           ORDER BY window_start DESC, psi DESC LIMIT 1""",
        (since, champion),
    ).fetchone()
    return f"drift alert for {drift[0]} in the week from {drift[1]}" if drift else None


def step(conn: psycopg.Connection, cfg: Config) -> str:
    """One automatic step, run after each round of checks."""
    now = deployment.current(conn)
    if now is None:
        return "no model is live yet"
    if now.challenger:
        done = judge_challenger(conn, cfg)
        if done:
            return f"version {now.challenger} {done.event}"
        return f"version {now.challenger} is still being tested"
    if reason := reason_to_retrain(conn, cfg):
        try:
            started = retrain(conn, cfg, reason)
        except ValueError as error:  # too few frauds, for example: keep the model and say so
            return f"could not retrain ({reason}): {error}"
        return f"trained version {started.challenger}: {reason}"
    return "no reason to retrain"
