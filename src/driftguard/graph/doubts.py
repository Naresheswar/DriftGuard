"""Is the graph network's result real? Checks on the finished model with the real data.

1. Scramble everything after a moment, and every result not yet known then. No score may move.
2. Hide past results, or one kind of link, and see how much the ranking suffers. This shows where
   the advantage comes from. The network is not trained again, so it slightly overstates the loss.
"""

import pickle
from dataclasses import fields, replace
from datetime import timedelta

import polars as pl
import torch
from sklearn.metrics import average_precision_score

from driftguard.config import Config
from driftguard.graph.compare import folder, load_graph, load_table, margins
from driftguard.graph.neighbours import NOBODY
from driftguard.graph.network import Graph

NAME = "graph neural network"


def on_processor(graph: Graph) -> Graph:
    """Graphics cards add numbers in a varying order, so even equal data gives tiny differences.

    The processor is exactly repeatable, which lets the check demand no difference at all.
    """
    moved = {}
    for field in fields(graph):
        value = getattr(graph, field.name)
        if isinstance(value, dict):
            value = {name: links.cpu() for name, links in value.items()}
        moved[field.name] = value.cpu() if isinstance(value, torch.Tensor) else value
    return Graph(**moved)


def scramble_after(graph: Graph, moment: int, seed: int = 0) -> Graph:
    """Later payments get another payment's facts. Results unknown at `moment` are flipped."""
    maker = torch.Generator(device=graph.seconds.device).manual_seed(seed)
    later = torch.nonzero(graph.seconds > moment).squeeze(1)
    mixed = later[torch.randperm(len(later), generator=maker, device=later.device)]
    numbers, codes = graph.numbers.clone(), graph.codes.clone()
    numbers[later], codes[later] = graph.numbers[mixed], graph.codes[mixed]
    unknown = graph.seconds > moment - graph.delay
    return replace(graph, numbers=numbers, codes=codes, fraud=graph.fraud ^ unknown)


def check(cfg: Config) -> dict:
    rows = load_table(cfg, stream=False)
    graph = load_graph(rows, cfg)
    saved = pickle.loads((folder(cfg) / f"{NAME.replace(' ', '_')}.pkl").read_bytes())
    model = saved["models"][0]
    start, end = cfg.split.valid_start, cfg.split.stream_start
    result, exact = {"future": []}, on_processor(graph)
    for days in (30, 90, 150):
        moment = start + timedelta(days=days)
        window = rows.filter(
            pl.col("event_time").is_between(moment - timedelta(days=1), moment, closed="both")
        )
        until = int(window["event_time"].dt.epoch("s").max())
        broken = scramble_after(exact, until)
        # For the whole day only later payments are scrambled: some results arrive during it.
        later_only = replace(broken, fraud=exact.fraud ^ (exact.seconds > until))
        last = window.filter(pl.col("event_time") == window["event_time"].max())
        result["future"].append(
            {
                "moment": str(window["event_time"].max()),
                "payments": window.height,
                "changed_scores": int(
                    (
                        margins(NAME, model, window, exact)
                        != margins(NAME, model, window, later_only)
                    ).sum()
                ),
                "last_minute_payments": last.height,
                "last_minute_changed": int(
                    (margins(NAME, model, last, exact) != margins(NAME, model, last, broken)).sum()
                ),
            }
        )
    valid = rows.filter(pl.col("event_time").is_between(start, end, closed="left"))
    y = valid["is_fraud"].to_numpy()

    def without(link: str) -> Graph:
        gone = torch.full_like(graph.neighbours[link], NOBODY)
        return replace(graph, neighbours={**graph.neighbours, link: gone})

    views = {
        "everything": graph,
        "past results hidden": replace(graph, fraud=torch.zeros_like(graph.fraud)),
        "no links to the customer's payments": without("customer"),
        "no links to the merchant's latest payments": without("merchant"),
        "no links to the merchant's known payments": without("merchant_known"),
    }
    result["pr_auc"] = {
        name: float(average_precision_score(y, margins(NAME, model, valid, view)))
        for name, view in views.items()
    }
    score = margins(NAME, model, valid, graph)
    result["by_channel"] = {
        channel: {
            "frauds": int(y[part].sum()),
            "pr_auc": float(average_precision_score(y[part], score[part])),
        }
        for channel in valid["channel"].unique().sort().to_list()
        if y[part := (valid["channel"] == channel).to_numpy()].any()
    }
    result["busy_minutes"] = near_twins(rows, start, end)
    return result


def near_twins(rows: pl.DataFrame, start, end) -> dict:
    """How often another customer paid at the same merchant within the hour before."""
    ordered = rows.sort("event_time", "transaction_id")
    before = ordered.select(
        "event_time",
        "is_fraud",
        close=pl.col("event_time") - pl.col("event_time").shift(1).over("merchant_id")
        <= timedelta(hours=1),
        other=pl.col("customer_id") != pl.col("customer_id").shift(1).over("merchant_id"),
        both=pl.col("is_fraud").shift(1).over("merchant_id"),
    ).filter(pl.col("event_time").is_between(start, end, closed="left"))
    near = pl.col("close") & pl.col("other")
    return {
        name: {
            "share_with_a_recent_other_customer": float(part.select(near.mean()).item() or 0),
            "share_where_that_payment_was_fraud": float(
                part.filter(near).select(pl.col("both").mean()).item() or 0
            ),
        }
        for name, part in (
            ("fraud", before.filter("is_fraud")),
            ("honest", before.filter(~pl.col("is_fraud"))),
        )
    }


def report(result: dict) -> None:
    for row in result["future"]:
        print(
            f"  up to {row['moment']}: {row['changed_scores']} of {row['payments']:,} scores moved;"
            f" {row['last_minute_changed']} of {row['last_minute_payments']} in the last minute"
        )
    for name, value in result["pr_auc"].items():
        print(f"  {name:<46}PR-AUC {value:.4f}")
    print(f"  {result['by_channel']}\n  {result['busy_minutes']}")
