"""Command line entry point. Run `driftguard --help` for the list."""

import argparse
import json
import math
import os
import platform
import sys
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import polars as pl
import psycopg
import uvicorn
from confluent_kafka import KafkaException
from mlflow import MlflowClient
from redis import Redis, RedisError

from driftguard.config import Config, load_config
from driftguard.data.load import clean, scan_raw, sha256, write_window
from driftguard.data.split import PERIODS, period, with_known_labels
from driftguard.data.validate import count_repeats, fraud_by_period, validate
from driftguard.evaluation.metrics import Costs, choose_threshold, evaluate, pr_auc_interval
from driftguard.evaluation.shortcuts import shortcut_audit
from driftguard.experiment import report
from driftguard.experiment.runner import build_scenarios, run_all
from driftguard.feature_store import export, online
from driftguard.features.batch import build_features
from driftguard.features.core import FEATURES
from driftguard.lifecycle import deployment, manage
from driftguard.models.registry import (
    champion_version,
    has_champion,
    load_version,
    register_first,
    set_alias,
)
from driftguard.models.rule import amount_ratio
from driftguard.models.train import train_all
from driftguard.monitoring import checks
from driftguard.serving.scorer import LoadedModel
from driftguard.serving.store import create_tables
from driftguard.simulation.drill import run_drill
from driftguard.simulation.generated import generate
from driftguard.simulation.lifecycle_drill import run_lifecycle_drill
from driftguard.streaming import pipeline
from driftguard.streaming import replay as replayer


def _save(cfg: Config, name: str, content: dict) -> None:
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.reports_dir / f"{name}.json"
    body = {"dataset": cfg.dataset_label, **content}
    path.write_text(json.dumps(body, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved {path}")


def _read(cfg: Config) -> tuple[pl.DataFrame, pl.DataFrame]:
    paths = [cfg.processed_dir / f"{n}.parquet" for n in ("transactions", "labels")]
    if not all(p.exists() for p in paths):
        raise FileNotFoundError("Prepared data not found. Run `driftguard prepare` first.")
    return pl.read_parquet(paths[0]), pl.read_parquet(paths[1])


def prepare(cfg: Config) -> None:
    raw = scan_raw(cfg.raw_csv)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    full = cfg.processed_dir / "full.parquet"
    print("Converting CSV to Parquet...")
    clean(raw).sink_parquet(full)
    cleaned = pl.scan_parquet(full)

    print("Checking data...")
    report = validate(cleaned)
    for warning in report["warnings"]:
        print(f"  WARNING: {warning}")
    for error in report["errors"]:
        print(f"  ERROR: {error}")
    if not report["errors"]:
        transactions, _ = write_window(cleaned, cfg.split, cfg.label_delay, cfg.processed_dir)
        window = pl.scan_parquet(transactions)
        report["window_rows"] = window.select(pl.len()).collect().item()
        report["window_repeated_rows"] = count_repeats(window)
        print(f"  Rows: {report['stats']['rows']:,} in file, {report['window_rows']:,} in window")
        print(f"  Repeated rows in window: {report['window_repeated_rows']:,}")
    _save(cfg, "data_checks", {**report, "raw_sha256": sha256(cfg.raw_csv)})
    if report["errors"]:
        raise ValueError("Data checks failed; fix the errors above before continuing")


def profile(cfg: Config) -> None:
    full = cfg.processed_dir / "full.parquet"
    if not full.exists():
        raise FileNotFoundError("Prepared data not found. Run `driftguard prepare` first.")
    cleaned = pl.scan_parquet(full)
    yearly, monthly = fraud_by_period(cleaned, "1y"), fraud_by_period(cleaned, "1mo")
    transactions, labels = _read(cfg)
    splits = []
    for name in PERIODS:
        rows = period(transactions, cfg.split, name)
        frauds = rows.join(labels.filter("is_fraud"), on="transaction_id", how="semi").height
        splits.append({"period": name, "transactions": rows.height, "frauds": frauds})
    in_window = monthly.filter(
        pl.col("period").is_between(cfg.split.warmup_start, cfg.split.stream_end, closed="left")
    )
    empty = in_window.filter(pl.col("frauds") == 0)["period"].dt.strftime("%Y-%m").to_list()
    with pl.Config(
        tbl_rows=-1,
        tbl_formatting="ASCII_MARKDOWN",  # box characters crash when piped on Windows
        tbl_hide_dataframe_shape=True,
        tbl_hide_column_data_types=True,
    ):
        print(yearly.with_columns(pl.col("period").dt.year()))
        print(pl.DataFrame(splits))
    print(f"Months in window with no fraud: {empty or 'none'}")
    _save(
        cfg,
        "profile",
        {
            "splits": splits,
            "months_without_fraud": empty,
            "yearly": yearly.to_dicts(),
            "monthly": monthly.to_dicts(),
        },
    )


def audit(cfg: Config) -> None:
    transactions, labels = _read(cfg)
    split = cfg.split
    train = with_known_labels(period(transactions, split, "train"), labels, split.valid_start)
    # Validation is judged afterwards, once all of its labels exist.
    valid = with_known_labels(
        period(transactions, split, "valid"), labels, split.stream_start + cfg.label_delay
    )
    results = shortcut_audit(train, valid)
    base = valid["is_fraud"].mean()
    print(f"No-skill PR-AUC: {base:.4f}\n")
    for row in results:
        row["suspicious"] = row["pr_auc"] >= cfg.suspicious_pr_auc
    for title, rows in (
        ("Single columns", [r for r in results if "+" not in r["columns"]]),
        ("Top 10 pairs", [r for r in results if "+" in r["columns"]][:10]),
    ):
        print(title)
        for row in rows:
            flag = "  <-- investigate" if row["suspicious"] else ""
            print(f"  {row['columns']:<26}{row['pr_auc']:.4f}{flag}")
    _save(cfg, "shortcut_audit", {"no_skill_pr_auc": base, "results": results})


def baseline(cfg: Config) -> None:
    transactions, labels = _read(cfg)
    split = cfg.split
    costs = Costs(cfg.false_alarm_cost, cfg.missed_fraud_multiplier)
    # The stream period is removed before scoring: it stays unseen until the experiment.
    seen = transactions.filter(pl.col("event_time") < split.stream_start)
    scores = {
        "amount_only": seen.select("transaction_id", score="amount"),
        "amount_vs_usual": amount_ratio(seen, cfg.min_history),
    }
    results = {}
    for name, score in scores.items():
        scored = seen.join(score, on="transaction_id", maintain_order="left", validate="1:1")
        train = with_known_labels(period(scored, split, "train"), labels, split.valid_start)
        valid = with_known_labels(
            period(scored, split, "valid"), labels, split.stream_start + cfg.label_delay
        )
        columns = ("is_fraud", "score", "amount")
        threshold = choose_threshold(*(train[c].to_numpy() for c in columns), costs)
        y, s, amounts = (valid[c].to_numpy() for c in columns)
        result = evaluate(y, s, amounts, threshold, costs, cfg.max_fpr)
        result["pr_auc_95_interval"] = pr_auc_interval(
            y, s, valid["customer_id"].to_numpy(), cfg.bootstrap_samples, cfg.seed
        )
        results[name] = result
        print(f"\n{name}")
        for key, value in result.items():
            print(f"  {key:<24}{value}")
    _save(cfg, "baseline", {"threshold_from": "train", "measured_on": "valid", "rules": results})


def features(cfg: Config) -> None:
    transactions, _ = _read(cfg)
    seen = transactions.filter(pl.col("event_time") < cfg.split.stream_start)
    started = time.perf_counter()
    built = build_features(seen)
    built.write_parquet(cfg.processed_dir / "features.parquet")
    print(f"Built {built.height:,} rows in {time.perf_counter() - started:.0f}s (stream excluded)")


def train(cfg: Config) -> None:
    _, labels = _read(cfg)
    report = json.loads((cfg.reports_dir / "data_checks.json").read_text(encoding="utf-8"))
    _save(cfg, "models", train_all(_seen_rows(cfg), labels, cfg, report["raw_sha256"]))


def graph_doubts(cfg: Config) -> None:
    from driftguard.graph.doubts import check, report

    result = check(cfg)
    report(result)
    _save(cfg, "graph_doubts", result)


def graph_compare(cfg: Config, stream: bool, trials: int) -> None:
    from driftguard.graph.compare import compare  # needs PyTorch, which nothing else does

    labels = pl.read_parquet(cfg.processed_dir / "labels.parquet")
    result = compare(labels, cfg, stream, trials)
    _save(cfg, "graph_stream" if stream else "graph_validation", result)


def onnx(cfg: Config) -> None:
    from driftguard.models.onnx_speed import measure

    result = measure(load_version(cfg, champion_version(cfg)), cfg)
    for name in ("latest_history", "hard_rows"):
        print(f"{name}: {result[name]}")
    for size, both in result["speed"].items():
        shown = {name: round(value["median_ms"], 3) for name, value in both.items()}
        print(f"  {int(size):>7,} rows, median ms: {shown}")
    shown = {n: round(v["median_ms"], 3) for n, v in result["one_answer_with_reasons"].items()}
    print(f"  one answer with reasons, median ms: {shown}")
    _save(cfg, "onnx", result)


def study(cfg: Config, name: str) -> None:
    from driftguard.experiment.hidden_labels import run_study

    champion = load_version(cfg, _first_version(cfg)).model.scorer
    print(f"{name}: 5 seeds each, on the held-back stream (simulated choices)", flush=True)
    _save(cfg, f"study_{name}", run_study(name, champion, cfg))


def evade(cfg: Config) -> None:
    from driftguard.simulation.evasion import harden

    champion = load_version(cfg, _first_version(cfg)).model
    transactions, labels = _read(cfg)
    result = harden(champion, transactions, labels, cfg)
    for name in ("current", "trained on evasions"):
        found = result[name]
        print(f"\n{name} model: SIMULATED changes to {found['caught_unchanged']:,} caught frauds")
        for change, value in found["changes"].items():
            print(
                f"  {change:<32}got through {value['got_through']:6.1%}   "
                f"money taken {value['money_taken']:6.1%}"
            )
        print(f"  on ordinary payments: {found['ordinary']}")
    _save(cfg, "evasion_simulated", result)


def _first_version(cfg: Config) -> str:
    """The model from `driftguard train`, whatever is live now. It has seen no stream data."""
    versions = MlflowClient(cfg.mlflow.tracking_uri).search_model_versions(
        f"name='{cfg.serving.model_uri.removeprefix('models:/').split('@')[0]}'"
    )
    return str(min(int(v.version) for v in versions))


def _redis(cfg: Config) -> Redis:
    return Redis.from_url(cfg.serving.redis_url, socket_connect_timeout=5)


def seed(cfg: Config, reset: bool) -> None:
    transactions, _ = _read(cfg)
    print("Building customer histories up to the start of the stream...")
    with _redis(cfg) as redis:
        print(f"Stored {replayer.seed(cfg, transactions, redis, reset):,} customers")
    with psycopg.connect(cfg.serving.postgres_url) as conn:
        first = deployment.current(conn)
    if first:
        set_alias(cfg, "champion", first.champion)  # later models were removed by the reset
        print(f"Model version {first.champion} is live")


def serve(cfg: Config) -> None:
    uvicorn.run(
        "driftguard.serving.app:from_environment",
        factory=True,
        host=cfg.serving.host,
        port=cfg.serving.port,
        workers=cfg.serving.workers,
        access_log=False,
    )


def _seen_rows(cfg: Config) -> pl.DataFrame:
    """Transactions joined with their training features, from before the stream."""
    path = cfg.processed_dir / "features.parquet"
    if not path.exists():
        raise FileNotFoundError("Features not found. Run `driftguard features` first.")
    transactions, _ = _read(cfg)
    built = pl.read_parquet(path)
    seen = transactions.filter(pl.col("event_time") < cfg.split.stream_start)
    if not seen["transaction_id"].equals(built["transaction_id"]):
        raise ValueError("Features are out of date. Run `driftguard features` again.")
    # Raw columns that share a name with a feature hold the same value, so keep one copy.
    return seen.drop("amount", "mcc").join(
        built, on="transaction_id", maintain_order="left", validate="1:1"
    )


def _champion(cfg: Config) -> LoadedModel:
    return load_version(cfg, champion_version(cfg))


def reference(cfg: Config) -> None:
    """Save what the champion looked like on the validation period."""
    _, labels = _read(cfg)
    known_by = cfg.split.stream_start + cfg.label_delay
    valid = with_known_labels(period(_seen_rows(cfg), cfg.split, "valid"), labels, known_by)
    loaded = _champion(cfg)
    with psycopg.connect(cfg.serving.postgres_url) as conn:
        create_tables(conn)
        profile = checks.make_reference(conn, loaded, valid, valid["is_fraud"].to_numpy())
    print(f"Saved reference for model version {loaded.version}: PR-AUC {profile['pr_auc']:.4f}")


def monitor(cfg: Config, config_path: Path, every: int | None) -> None:
    from driftguard.monitoring.flow import monitoring, repeat  # Prefect is slow to import

    config = str(config_path)
    if every is None:
        for key, value in monitoring(config).items():
            print(f"  {key:<28}{value}")
    else:
        repeat(config, every)


def prefect(cfg: Config) -> None:
    from driftguard.monitoring.flow import start_server

    start_server()


def drill(cfg: Config) -> None:
    transactions, labels = _read(cfg)
    loaded = _champion(cfg)
    with psycopg.connect(cfg.serving.postgres_url) as conn:
        found = conn.execute(
            "SELECT profile FROM reference_profiles WHERE model_version = %s", (loaded.version,)
        ).fetchone()
    if found is None:
        raise ValueError("No reference saved. Run `driftguard reference` first.")
    result = run_drill(transactions, labels, found[0], loaded, cfg)
    print("SIMULATED CHANGES (April to June 2016)")
    for name, r in result["scenarios"].items():
        top = ", ".join(f"{k} {v:.2f}" for k, v in list(r["median_psi"].items())[:3])
        print(f"\n{name}")
        print(f"  weeks with a PSI alert   {r['weeks_with_alert']} of {r['weeks']}")
        print(f"  weeks with any signal    {r['weeks_with_warning_or_alert']} of {r['weeks']}")
        print(f"  highest median PSI       {top}")
        for p in r["performance"]:
            pr_auc = "n/a" if p["pr_auc"] is None else f"{p['pr_auc']:.3f}"
            print(
                f"  4 weeks: PR-AUC {pr_auc} ({p['status']}), caught "
                f"{p['frauds_caught']} of {p['frauds']}, cost ${p['total_cost']:,.0f}"
            )
    _save(cfg, "drill_simulated", result)


def replay(
    cfg: Config, limit: int | None, days: int | None, rate: float | None, workers: int
) -> None:
    transactions, _ = _read(cfg)
    rows = replayer.not_yet_sent(replayer.stream_rows(transactions, cfg), cfg)
    if rows.is_empty():
        raise ValueError("Every stream transaction has already been sent")
    until = None
    if days is not None:
        first_day = rows["event_time"].min().date()
        until = datetime.combine(first_day, datetime.min.time()) + timedelta(days=days)
        rows = rows.filter(pl.col("event_time") < until)
    else:
        rows = rows.head(limit)
    first, last = rows["event_time"].min(), rows["event_time"].max()
    print(f"Sending {rows.height:,} transactions from {first} to {last}")
    with psycopg.connect(cfg.serving.postgres_url, autocommit=True) as conn:
        create_tables(conn)
        result = replayer.replay(
            rows,
            cfg.serving.api_url,
            rate,
            workers,
            on_progress=lambda moment: checks.advance_clock(conn, moment),
        )
        if until is not None:
            checks.advance_clock(conn, until)  # whole days were sent
        print(f"Simulated time is now {checks.read_clock(conn)}")
    for key, value in result.items():
        print(f"  {key:<12}{value:,.1f}" if isinstance(value, float) else f"  {key:<12}{value:,}")


def feast_export(cfg: Config, sample: int) -> None:
    """Dated histories for Feast, and a sample of training payments to check it with."""
    transactions, _ = _read(cfg)
    before = transactions.filter(pl.col("event_time") < cfg.split.stream_start)
    folder = cfg.processed_dir / "feast"
    tables = export.build_tables(before)
    export.write(tables, folder)
    for name, table in tables.items():
        print(f"  {name:<20}{table.height:>12,} rows")
    built = pl.read_parquet(cfg.processed_dir / "features.parquet")
    training = export.requests(before).filter(
        pl.col("event_time").is_between(cfg.split.train_start, cfg.split.valid_start, "left")
    )
    chosen = training.sample(min(sample, training.height), seed=cfg.seed).sort("transaction_id")
    chosen.write_parquet(folder / "requests.parquet")
    chosen.select("transaction_id").join(
        built, on="transaction_id", maintain_order="left", validate="1:1"
    ).write_parquet(folder / "expected.parquet")
    print(f"  {'requests to check':<20}{chosen.height:>12,} rows")


def _streaming_only(cfg: Config) -> None:
    if not cfg.serving.postgres_url.endswith("_stream"):
        raise ValueError("Add `--config configs/streaming.yaml` before this command")


def stream_setup(cfg: Config, reset: bool) -> None:
    _streaming_only(cfg)
    pipeline.create_database(cfg)
    seed(cfg, reset)
    print(f"Sent {pipeline.send_histories(cfg):,} customer histories to Kafka")


def stream_score(cfg: Config) -> None:
    from driftguard.streaming.worker import run

    _streaming_only(cfg)
    run(cfg)


def stream(cfg: Config, limit: int, rate: float | None, patience: float) -> None:
    """Like `replay`, but through Kafka, Flink and the scoring worker."""
    _streaming_only(cfg)
    transactions, _ = _read(cfg)
    rows = replayer.not_yet_sent(replayer.stream_rows(transactions, cfg), cfg).head(limit)
    if rows.is_empty():
        raise ValueError("Every stream transaction has already been sent")
    last = rows["event_time"].max()
    print(f"Sending {rows.height:,} transactions from {rows['event_time'].min()} to {last}")
    result = pipeline.send_and_wait(rows, cfg, rate, patience)
    with psycopg.connect(cfg.serving.postgres_url) as conn:
        checks.advance_clock(conn, last)
    _save(cfg, "stream_latest", {"target_rate": rate, **result})
    for key, value in result.items():
        print(f"  {key:<24}{value:,.1f}" if isinstance(value, float) else f"  {key:<24}{value:,}")


def feast_online(cfg: Config, limit: int, rates: list[float]) -> None:
    """How often would a service that asks Feast at request time see an outdated history?"""
    _streaming_only(cfg)
    transactions, _ = _read(cfg)
    unsent = replayer.not_yet_sent(replayer.stream_rows(transactions, cfg), cfg)
    results = []
    for number, rate in enumerate(rates):
        rows = unsent.slice(number * limit, limit)
        with pipeline.sending(cfg) as send:
            asked = online.ask_then_send(rows, cfg.streaming.feast_url, rate, send)
        with psycopg.connect(cfg.serving.postgres_url, autocommit=True) as conn:
            pipeline.wait_until_stored(conn, rows["transaction_id"].to_list())
            checks.advance_clock(conn, rows["event_time"].max())
            truth = {
                id_: tuple(math.nan if found[f] is None else found[f] for f in FEATURES)
                for id_, found in conn.execute(
                    """SELECT transaction_id, features FROM predictions
                       WHERE role = 'current' AND transaction_id = ANY(%s)""",
                    (list(asked["values"]),),
                )
            }
        found = online.compare_with(asked.pop("values"), truth)
        results.append({"rate": rate, **found, **asked})
        print(
            f"  {rate:g}/s: {found['rows_with_different_features']:,} of {found['transactions']:,} "
            f"outdated; answered at {asked['per_second']:.0f}/s, median {asked['p50_ms']:.0f}, "
            f"p95 {asked['p95_ms']:.0f} ms"
        )
    _save(cfg, "feast_online", {"results": results})


def experiment(cfg: Config) -> None:
    build_scenarios(*_read(cfg), cfg)
    first = _champion(cfg)
    results = run_all(first.model.scorer, cfg)
    table = report.aggregate(results, cfg)
    _save(cfg, "experiment", {"seeds": cfg.experiment.seeds, "scenarios": table})
    document = Path("docs/experiment_report.md")
    report.chart(results, document.parent / "monthly_cost.png", cfg)
    report.insert(document, report.markdown(table))
    print(f"Updated {document}")


def loadtest(cfg: Config, rates: list[int], seconds: int, workers: int) -> None:
    """Send the next stream transactions at fixed rates and record the response times."""
    transactions, _ = _read(cfg)
    rows = replayer.not_yet_sent(replayer.stream_rows(transactions, cfg), cfg)
    if rows.height < (sum(rates) + rates[0]) * seconds:
        raise ValueError("Not enough unsent stream transactions left")
    results, start = [], 0
    for step, rate in enumerate([rates[0], *rates]):
        part = rows.slice(start, rate * seconds)
        start += part.height
        result = replayer.replay(part, cfg.serving.api_url, rate, workers)
        if step == 0:
            continue  # warm-up: fills Redis and is not reported
        health = httpx.get(f"{cfg.serving.api_url}/health", timeout=5).json()
        results.append({"target_rate": rate, "silent_model": health["silent_version"], **result})
        print(
            f"  {rate:>4}/s wanted, {result['per_second']:>6.1f}/s reached: "
            f"median {result['p50_ms']:.0f}, p95 {result['p95_ms']:.0f}, "
            f"p99 {result['p99_ms']:.0f} ms"
        )
    machine = {
        "service_workers": cfg.serving.workers,
        "system": platform.platform(),
        "cpus": os.cpu_count(),
        "client_connections": workers,
    }
    _save(cfg, "load_test_latest", {"measured_from": "due time", **machine, "results": results})


def check_live(cfg: Config) -> None:
    from driftguard.models.onnx_model import TOLERANCE

    transactions, _ = _read(cfg)
    with psycopg.connect(cfg.serving.postgres_url) as conn:
        versions = conn.execute(
            "SELECT DISTINCT model_version FROM predictions WHERE role = 'current' ORDER BY 1"
        ).fetchall()
    if not versions:
        raise ValueError("Nothing has been scored yet. Run `driftguard replay` first.")
    for (version,) in versions:
        print(f"Model version {version}")
        result = replayer.check_live(cfg, transactions, load_version(cfg, version))
        for key, value in result.items():
            print(f"  {key:<37}{value:,}" if key != "by_feature" else f"  {key:<37}{value}")
        # ONNX uses less precise numbers than XGBoost, so scores may differ in the sixth decimal.
        if (
            result["rows_with_different_features"]
            or result["different_decisions"]
            or result["largest_score_difference"] > TOLERANCE
        ):
            raise ValueError("Live and offline scoring do not match")
    print("Live and offline scoring match")


def retrain(cfg: Config, reason: str) -> None:
    print("Training on everything whose true result is known...")
    with psycopg.connect(cfg.serving.postgres_url, autocommit=True) as conn:
        done = manage.retrain(conn, cfg, reason)
    print(f"Version {done.challenger} now scores silently. Version {done.champion} stays live.")


def rollback(cfg: Config) -> None:
    started = time.perf_counter()
    with psycopg.connect(cfg.serving.postgres_url, autocommit=True) as conn:
        done = deployment.rollback(conn)
        running = deployment.wait_for_workers(conn, done.id)
    if running:
        seconds = time.perf_counter() - started
        print(f"Version {done.champion} live in all {running} workers after {seconds:.1f}s")
    else:
        print(f"The service is not running. It will start with version {done.champion}.")
    # Last on purpose: a rollback must not depend on MLflow.
    set_alias(cfg, "champion", done.champion)


def models(cfg: Config) -> None:
    with psycopg.connect(cfg.serving.postgres_url) as conn:
        now = deployment.current(conn)
        rows = conn.execute(
            """SELECT stream_time, event, champion, challenger, details
               FROM deployments ORDER BY id"""
        ).fetchall()
    if now is None:
        raise ValueError("No model is live yet. Run `driftguard serve` first.")
    print(f"Live: {now.champion}   Testing: {now.challenger}   Roll back to: {now.previous}\n")
    for moment, event, champion, challenger, details in rows:
        testing = f", testing {challenger}" if challenger else ""
        print(f"{moment or 'before the stream'}  {event}: live {champion}{testing}")
        if "reason" in details:
            print(f"    reason: {details['reason']}")
        _print_rules(details.get("rules", []))


def _print_rules(rules: list[dict]) -> None:
    for r in rules:
        verdict = "pass" if r["passed"] else "FAIL"
        print(f"    {verdict}  {r['rule']}: {r['found']} (needed: {r['needed']})")


def lifecycle_drill(cfg: Config) -> None:
    transactions, labels = _read(cfg)
    built = pl.read_parquet(cfg.processed_dir / "features.parquet")
    print("SIMULATED CHANGES: change on 1 July 2016, retrained on 1 September")
    result = run_lifecycle_drill(transactions, labels, built, _champion(cfg), cfg)
    for name, r in result["results"].items():
        print(f"\n{name}: {'PROMOTED' if r['passed'] else 'REJECTED'}")
        if "reason" in r:
            print(f"    {r['reason']}")
        else:
            print(f"    judged on {r['test_days']} days, {r['frauds']} frauds")
        _print_rules(r["rules"])
        if later := r.get("afterwards"):
            low, high = later["cost_change_95_interval"]
            print(
                f"    after the test, to {later['until']} ({later['frauds']} frauds): "
                f"${later['old_cost']:,.0f} to ${later['new_cost']:,.0f}, "
                f"change ${low:,.0f} to ${high:,.0f}, "
                f"PR-AUC {later['old_pr_auc']:.3f} to {later['new_pr_auc']:.3f}"
            )
    _save(cfg, "lifecycle_drill_simulated", result)


def setup(cfg: Config) -> None:
    """Everything needed before the first `serve`. Finished steps are skipped."""
    if cfg.generated_rows and not cfg.raw_csv.exists():
        print("Generating demo data...")
        generate(cfg.raw_csv, cfg.generated_rows)
    steps = (
        (prepare, cfg.processed_dir / "transactions.parquet"),
        (features, cfg.processed_dir / "features.parquet"),
        (train, cfg.reports_dir / "models.json"),
    )
    for step, result in steps:
        if not result.exists():
            print(f"\n== {step.__name__} ==")
            step(cfg)
    if not has_champion(cfg):
        trained = json.loads((cfg.reports_dir / "models.json").read_text(encoding="utf-8"))
        version = register_first(cfg, trained["models"]["xgboost_mcc"]["run_id"])
        print(f"Registered xgboost_mcc as version {version}")
    with psycopg.connect(cfg.serving.postgres_url) as conn:
        create_tables(conn)
        seeded, watched = conn.execute(
            """SELECT EXISTS (SELECT 1 FROM customer_snapshots),
                      EXISTS (SELECT 1 FROM reference_profiles)"""
        ).fetchone()
    if not seeded:
        seed(cfg, reset=False)
    if not watched:
        reference(cfg)
    print("\nReady")


def up(cfg: Config) -> None:
    setup(cfg)
    serve(cfg)


def demo(cfg: Config, rate: float) -> None:
    """Replay the stream week by week, running every check after each week."""
    print(f"DATA: {cfg.dataset_label}")
    with psycopg.connect(cfg.serving.postgres_url, autocommit=True) as conn:
        while True:
            try:
                replay(cfg, limit=None, days=7, rate=rate, workers=8)
            except ValueError:
                print("\nThe stream is finished\n")
                break
            checks.release_labels(conn, cfg.processed_dir / "labels.parquet", cfg)
            for row in checks.run_drift(conn, cfg):
                if row["status"] == "alert":
                    print(f">> DRIFT ALERT: {row['feature']}, PSI {row['psi']:.2f}")
            for row in checks.run_performance(conn, cfg):
                pr_auc = "n/a" if row["pr_auc"] is None else f"{row['pr_auc']:.2f}"
                print(f">> PERFORMANCE from {row['window_start']:%d %b}: {row['status']}, {pr_auc}")
            print(f">> MODEL: {manage.step(conn, cfg)}\n", flush=True)
    models(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(prog="driftguard")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, function: Callable, help_text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_text)
        command.set_defaults(function=function)
        return command

    add("setup", setup, "do every step needed before the first `serve`, skipping finished ones")
    add("up", up, "setup, then serve")
    command = add("demo", demo, "replay the whole stream with weekly checks")
    command.add_argument("--rate", type=float, default=150, help="transactions per second")
    add("prepare", prepare, "check the CSV and convert it")
    add("profile", profile, "show fraud by year and split")
    add("audit", audit, "look for columns that give the answer away")
    add("baseline", baseline, "score two simple rules")
    add("features", features, "build training features")
    add("train", train, "tune, train and compare models")
    add("graph-doubts", graph_doubts, "check the graph network's result for leakage")
    command = add("graph-compare", graph_compare, "test graph features and a graph neural network")
    command.add_argument("--stream", action="store_true", help="final test; run it once, last")
    command.add_argument("--trials", type=int, default=15, help="settings to try per network")
    command = add("study", study, "simulate results that never arrive, or reviewing in some order")
    command.add_argument("name", choices=["blocking", "reviews"])
    add("evade", evade, "stress test: a simulated fraudster who avoids being flagged")
    add("onnx", onnx, "compare the live model with its ONNX version")
    command = add("seed", seed, "store customer histories before the stream")
    command.add_argument("--reset", action="store_true", help="delete stored transactions first")
    add("serve", serve, "start the scoring service")
    command = add("replay", replay, "send the next stream transactions to the service")
    amount = command.add_mutually_exclusive_group()
    amount.add_argument("--limit", type=int, default=5000, help="how many to send")
    amount.add_argument("--days", type=int, help="send whole simulated days instead")
    command.add_argument("--rate", type=float, help="per second; default is as fast as possible")
    command.add_argument("--workers", type=int, default=8)
    command = add("loadtest", loadtest, "measure response times at fixed request rates")
    command.add_argument("--rates", type=int, nargs="+", default=[50, 100, 150, 200])
    command.add_argument("--seconds", type=int, default=60)
    command.add_argument("--workers", type=int, default=32)
    add("reference", reference, "save the champion's normal behaviour for drift checks")
    command = add("monitor", monitor, "release labels, then check drift and performance")
    command.add_argument("--every", type=int, help="repeat every N seconds")
    add("prefect", prefect, "start the Prefect server, needed for `monitor --every`")
    add("drill", drill, "test the checks with simulated changes")
    command = add("retrain", retrain, "train a new model and start testing it silently")
    command.add_argument("--reason", default="requested by hand")
    add("rollback", rollback, "go back to the previous model now")
    add("models", models, "show the live model and every change so far")
    command = add("feast-export", feast_export, "write dated customer histories for Feast")
    command.add_argument("--sample", type=int, default=20_000, help="payments to check")
    command = add("stream-setup", stream_setup, "prepare the streaming database, send histories")
    command.add_argument("--reset", action="store_true", help="delete stored transactions first")
    add("stream-score", stream_score, "score the payments that Flink prepared")
    command = add("stream", stream, "send the next stream transactions through Kafka")
    command.add_argument("--limit", type=int, default=5000)
    command.add_argument("--rate", type=float, help="per second; default is as fast as possible")
    command.add_argument("--patience", type=float, default=60, help="seconds without any answer")
    command = add("feast-online", feast_online, "compare Feast's live features with Flink's")
    command.add_argument("--limit", type=int, default=3000, help="payments per rate")
    command.add_argument("--rates", type=float, nargs="+", default=[20, 100])
    add("experiment", experiment, "compare the retraining strategies on the stream")
    add("lifecycle-drill", lifecycle_drill, "test the promotion rules with simulated changes")
    add("check-live", check_live, "compare served results with an offline recalculation")

    options = vars(parser.parse_args())
    function, path = options.pop("function"), options.pop("config")
    os.environ["DRIFTGUARD_CONFIG"] = str(path)  # for the service's worker processes
    if options.pop("command") == "monitor":
        options["config_path"] = path
    try:
        function(load_config(path), **options)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"ERROR: {error}")
    except (psycopg.OperationalError, RedisError) as error:
        sys.exit(f"ERROR: cannot reach storage ({error}). Is `docker compose up` running?")
    except KafkaException as error:
        sys.exit(f"ERROR: Kafka problem ({error}). Is compose.streaming running?")
    except httpx.TransportError:
        sys.exit("ERROR: cannot reach the scoring service. Is `driftguard serve` running?")
