"""What the API accepts and returns."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, NaiveDatetime

Int32 = Annotated[int, Field(ge=0, lt=2**31)]
Int64 = Annotated[int, Field(ge=-(2**63), lt=2**63)]


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt field is an error, not ignored

    transaction_id: Annotated[int, Field(ge=0, lt=2**63)]
    customer_id: Int32
    card_id: Annotated[str, Field(min_length=1, max_length=64)]
    event_time: NaiveDatetime
    amount: Annotated[float, Field(allow_inf_nan=False, ge=-1e9, le=1e9)]
    merchant_id: Int64
    mcc: Int32
    city: Annotated[str, Field(max_length=200)]
    state: Annotated[str, Field(max_length=200)] | None = None
    channel: Literal["Chip Transaction", "Swipe Transaction", "Online Transaction"]


class Reason(BaseModel):
    feature: str
    value: float | None
    effect: Literal["raises risk", "lowers risk"]
    contribution: float
    text: str


class ScoreResponse(BaseModel):
    transaction_id: int
    score: float
    decision: Literal["flag", "allow"]
    threshold: float
    model_version: str
    reasons: list[Reason]
    repeated: bool = False  # True when this is the saved answer to an earlier request
