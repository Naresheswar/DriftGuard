"""Turn finished runs into tables and a chart. Nothing here is typed in by hand."""

from pathlib import Path

import numpy as np

from driftguard.config import Config
from driftguard.experiment.runner import REAL, SCENARIOS
from driftguard.experiment.strategies import DRIFT, NEVER, RULES, SCHEDULE, STRATEGIES

START, END = "<!-- results:start -->", "<!-- results:end -->"
AFTER, BEFORE, ALL = "after the change", "before the change", "whole stream"
PAIRS = ((RULES, NEVER), (RULES, SCHEDULE), (RULES, DRIFT), (SCHEDULE, NEVER))


def compare(new: list[dict], old: list[dict], phase: str, seed: int, samples: int = 2000) -> dict:
    """Cost difference, averaged over training seeds and resampled over whole customers.

    The seeds show how much training luck matters. Only the customers show how much the
    answer depends on who happened to be hit by fraud.
    """
    change = np.array([n["customer_costs"][phase] for n in new]) - np.array(
        [o["customer_costs"][phase] for o in old]
    )
    totals = change.mean(axis=0)
    rng = np.random.default_rng(seed)
    draws = [totals[rng.integers(len(totals), size=len(totals))].sum() for _ in range(samples)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "change": float(totals.sum()),
        "low": float(low),
        "high": float(high),
        "seeds_cheaper": int((change.sum(axis=1) < 0).sum()),
        "seeds": len(new),
    }


def aggregate(results: dict, cfg: Config) -> dict:
    table: dict = {}
    for scenario in SCENARIOS:
        for phase in (ALL, BEFORE, AFTER):
            rows = {}
            for strategy in STRATEGIES:
                found = [r["phases"][phase] for r in results[scenario][strategy]]
                rows[strategy] = {
                    key: {
                        "mean": float(np.mean([f[key] for f in found])),
                        "min": float(np.min([f[key] for f in found])),
                        "max": float(np.max([f[key] for f in found])),
                    }
                    for key in found[0]
                }
            differences = {
                f"{a} against {b}": compare(
                    results[scenario][a], results[scenario][b], phase, cfg.seed
                )
                for a, b in PAIRS
            }
            table.setdefault(scenario, {})[phase] = {
                "strategies": rows,
                "cost_differences": differences,
            }
    return table


def _spread(value: dict, form: str) -> str:
    mean, low, high = (format(value[k], form) for k in ("mean", "min", "max"))
    return mean if low == high else f"{mean} ({low} to {high})"


def _money(value: float) -> str:
    return f"{'-' if value < 0 else ''}${abs(value):,.0f}"


def markdown(table: dict) -> str:
    lines = []
    for scenario in SCENARIOS:
        phase = ALL if scenario == REAL else AFTER
        part = table[scenario][phase]
        first = part["strategies"][NEVER]
        lines += [
            f"### Change: {scenario}, {phase}",
            "",
            f"{first['frauds']['mean']:,.0f} frauds. Never alerting would cost "
            f"{_money(first['cost_if_never_alerting']['mean'])}.",
            "",
            "| Strategy | PR-AUC | Recall at 1% FPR | Total cost ($) | Predicted / actual fraud "
            "| Alerts | Models replaced | New models rejected |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for strategy, row in part["strategies"].items():
            lines.append(
                f"| {strategy} | {_spread(row['pr_auc'], '.3f')} "
                f"| {_spread(row['recall_at_max_fpr'], '.1%')} "
                f"| {_spread(row['total_cost'], ',.0f')} "
                f"| {_spread(row['predicted_to_actual'], '.2f')} "
                f"| {row['alerts']['mean']:,.0f} "
                f"| {_spread(row['replacements'], '.1f')} "
                f"| {_spread(row['rejections'], '.1f')} |"
            )
        lines += [
            "",
            "| Cost comparison | Change | 95% interval over customers | Cheaper in |",
            "|---|---|---|---|",
        ]
        for name, d in part["cost_differences"].items():
            lines.append(
                f"| {name} | {_money(d['change'])} | {_money(d['low'])} to {_money(d['high'])} "
                f"| {d['seeds_cheaper']} of {d['seeds']} seeds |"
            )
        lines.append("")
    return "\n".join(lines)


def chart(results: dict, path: Path, cfg: Config) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as dates
    import matplotlib.pyplot as plt

    # The baseline is grey; the three retraining strategies use the first three palette colours.
    colours = dict(zip(STRATEGIES, ("#666666", "#257de0", "#f47230", "#00b894"), strict=True))
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for axis, scenario in zip(axes.flat, SCENARIOS, strict=True):
        for strategy in STRATEGIES:
            runs = results[scenario][strategy]
            months = [np.datetime64(m) for m in runs[0]["monthly_cost"]]
            costs = np.array([list(r["monthly_cost"].values()) for r in runs]) / 1000
            axis.plot(months, costs.mean(axis=0), color=colours[strategy], lw=2, label=strategy)
        if scenario != REAL:
            axis.axvline(cfg.experiment.change_at, color="#9c9c9c", lw=1, ls=":")
        axis.set_title(f"Change: {scenario}", loc="left", fontsize=10, color="#191919")
        axis.grid(axis="y", color="#e6e6e6", lw=0.6)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(colors="#666666", labelsize=8, length=0)
        axis.xaxis.set_major_locator(dates.MonthLocator(bymonth=(1, 7)))
        axis.xaxis.set_major_formatter(dates.DateFormatter("%b %Y"))
    axes[0, 0].set_ylim(bottom=0)  # shared, and set last so that no panel is cut off
    for axis in axes[:, 0]:
        axis.set_ylabel("Cost per month, $ thousand", fontsize=8, color="#666666")
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles, names, loc="upper center", ncols=4, frameon=False, bbox_to_anchor=(0.5, 0.95)
    )
    figure.suptitle(
        f"Monthly cost of each retraining strategy, average of {len(cfg.experiment.seeds)} seeds "
        "(dotted line: simulated change begins)",
        fontsize=11, x=0.5, y=0.985,
    )  # fmt: skip
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)


def insert(document: Path, content: str) -> None:
    """Replace the generated part of the report and leave the written part alone."""
    text = document.read_text(encoding="utf-8")
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError(f"{document} needs one '{START}' and one '{END}' line")
    before, rest = text.split(START)
    after = rest.split(END)[1]
    document.write_text(f"{before}{START}\n\n{content}\n{END}{after}", encoding="utf-8")
