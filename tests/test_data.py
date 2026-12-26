from datetime import datetime

import polars as pl
import pytest

from driftguard.data.load import ORDER, clean, scan_raw
from driftguard.data.validate import count_repeats, validate


def test_raw_values_are_converted(raw, cleaned):
    row, source = cleaned.collect().row(0, named=True), raw.row(0, named=True)
    hour, minute = map(int, source["Time"].split(":"))
    assert row["event_time"] == datetime(
        source["Year"], source["Month"], source["Day"], hour, minute
    )
    assert row["amount"] == float(source["Amount"].replace("$", ""))
    assert row["card_id"] == f"{source['User']}-{source['Card']}"
    assert row["merchant_id"] == source["Merchant Name"]
    assert row["is_fraud"] == (source["Is Fraud?"] == "Yes")


def test_good_data_passes(cleaned):
    assert validate(cleaned)["errors"] == []


@pytest.mark.parametrize(
    ("column", "bad", "message"),
    [("Amount", "$abc", "amount"), ("Time", "25:99", "event_time"), ("Is Fraud?", "?", "is_fraud")],
)
def test_unreadable_values_are_errors(raw, column, bad, message):
    broken = raw.with_columns(pl.all().cast(pl.String)).with_row_index("transaction_id")
    broken = broken.with_columns(
        pl.when(pl.col("transaction_id") == 5).then(pl.lit(bad)).otherwise(column).alias(column)
    )
    assert any(message in e for e in validate(clean(broken.lazy()))["errors"])


def test_missing_column_is_reported(raw, tmp_path):
    raw.drop("MCC").write_csv(tmp_path / "bad.csv")
    with pytest.raises(ValueError, match="MCC"):
        scan_raw(tmp_path / "bad.csv")


def test_repeats_are_counted(prepared):
    transactions = prepared[0].unique(subset=pl.exclude("transaction_id"))
    copy = transactions.head(3).with_columns(pl.col("transaction_id") + 10**9)
    assert count_repeats(pl.concat([transactions, copy]).lazy()) == 3


def test_prepared_files_are_ordered_and_separate(prepared, split):
    transactions, labels = prepared
    assert transactions.equals(transactions.sort(ORDER))
    assert "is_fraud" not in transactions.columns
    assert transactions["transaction_id"].equals(labels["transaction_id"])
    assert transactions["event_time"].min() >= split.warmup_start
    assert transactions["event_time"].max() < split.stream_end
