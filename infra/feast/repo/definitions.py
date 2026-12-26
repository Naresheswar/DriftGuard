"""What Feast knows: three tables of customer history, and how they become model features.

Training and live lookups both go through `payment_features`, which calls the same `compute`
as everything else in this project.
"""

from datetime import timedelta
from typing import Any

from feast import Entity, FeatureView, Field, FileSource, RequestSource, ValueType
from feast.data_source import PushSource
from feast.on_demand_feature_view import on_demand_feature_view
from feast.types import Array, Float64, Int64, String

from driftguard.features.core import FEATURES

FOREVER = timedelta(0)  # a customer's history never expires

customer = Entity(name="customer", join_keys=["customer_id"], value_type=ValueType.INT64)
merchant = Entity(name="merchant", join_keys=["merchant_id"], value_type=ValueType.INT64)
place = Entity(name="place", join_keys=["place"], value_type=ValueType.STRING)


def history(name: str, entities: list[Entity], fields: list[Field]) -> FeatureView:
    file = FileSource(path=f"/state/history/{name}.parquet", timestamp_field="recorded_at")
    source = PushSource(name=f"{name}_push", batch_source=file)
    return FeatureView(name=name, entities=entities, schema=fields, source=source, ttl=FOREVER)


customer_history = history(
    "customer_history",
    [customer],
    [
        Field(name="purchases", dtype=Int64),
        Field(name="amount_sum", dtype=Float64),
        Field(name="log_sum", dtype=Float64),
        Field(name="log_square_sum", dtype=Float64),
        Field(name="last_time", dtype=Int64),
        Field(name="recent_times", dtype=Array(Int64)),
        Field(name="recent_spend", dtype=Array(Float64)),
    ],
)
# One row for each merchant or place a customer has used, dated at the first time.
customer_merchant = history(
    "customer_merchant", [customer, merchant], [Field(name="merchant_seen", dtype=Int64)]
)
customer_place = history(
    "customer_place", [customer, place], [Field(name="place_seen", dtype=Int64)]
)

# Known only when the payment arrives.
payment = RequestSource(
    name="payment",
    schema=[
        Field(name="paid_at", dtype=Int64),  # seconds
        Field(name="paid_amount", dtype=Float64),
        Field(name="paid_mcc", dtype=Int64),
        Field(name="paid_channel", dtype=String),
    ],
)


@on_demand_feature_view(
    sources=[customer_history, customer_merchant, customer_place, payment],
    schema=[Field(name=name, dtype=Float64) for name in FEATURES],
    mode="python",
)
def payment_features(inputs: dict[str, Any]) -> dict[str, Any]:
    from driftguard.feature_store.transform import payment_features as calculate

    return calculate(inputs)
