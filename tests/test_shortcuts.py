import polars as pl

from driftguard.evaluation.shortcuts import shortcut_audit, shortcut_rows


def test_audit_finds_a_shortcut_that_only_exists_in_a_pair(prepared):
    """Fraud depends on two columns together; neither one reveals it alone."""
    rows = (
        prepared[0]
        .with_row_index("i")
        .with_columns(
            mcc=pl.col("i") % 2,
            channel=(pl.col("i") // 2 % 2).cast(pl.String),
        )
    )
    rows = rows.with_columns(is_fraud=(pl.col("mcc") == 1) ^ (pl.col("channel") == "1"))
    half = rows.height // 2
    scores = {r["columns"]: r["pr_auc"] for r in shortcut_audit(rows[:half], rows[half:])}
    assert scores["mcc + channel"] > 0.99
    assert scores["mcc"] < 0.6
    assert scores["channel"] < 0.6


def test_shortcut_rows_need_enough_evidence_and_mostly_fraud():
    past = pl.DataFrame(
        {
            "shop": ["bad"] * 25 + ["rare"] * 5 + ["mixed"] * 40,
            "is_fraud": [True] * 30 + [True] * 10 + [False] * 30,
        }
    )
    later = pl.DataFrame({"shop": ["mixed", "bad", "rare", "unseen"]})
    assert shortcut_rows(past, later, ["shop"]).tolist() == [False, True, False, False]
