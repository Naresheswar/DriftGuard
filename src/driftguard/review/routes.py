"""The analyst's page and the three requests behind it."""

import math
from importlib.resources import files
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, StrictBool

from driftguard.features.core import FEATURES
from driftguard.review import queue
from driftguard.review.queue import Order, ReviewError

router = APIRouter(prefix="/review", tags=["review"])


class Decision(BaseModel):
    is_fraud: StrictBool


@router.get("", response_class=HTMLResponse)
def page() -> str:
    return files("driftguard.review").joinpath("page.html").read_text(encoding="utf-8")


@router.get("/queue")
def waiting(
    request: Request,
    order: Order = "uncertain",
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> dict:
    app = request.app
    with app.state.scorer.pool.connection() as conn:
        payments, counts = queue.waiting(conn, order, limit), queue.counts(conn)
    live = app.state.keeper.live.current
    for payment in payments:
        features = payment.pop("features")
        # The Kafka path saves reasons for flagged payments only, so work them out now.
        if not payment["reasons"] and payment["model_version"] == live.version:
            values = [math.nan if features[f] is None else features[f] for f in FEATURES]
            payment["reasons"] = live.score(tuple(values))["reasons"]
        # JavaScript rounds whole numbers this long, so send them as text.
        payment["transaction_id"] = str(payment["transaction_id"])
    return {"payments": payments, "reviewed": counts}


@router.put("/{transaction_id}")
def decide(request: Request, transaction_id: int, decision: Decision) -> dict:
    with request.app.state.scorer.pool.connection() as conn:
        try:
            queue.decide(conn, transaction_id, decision.is_fraud)
        except ReviewError as error:
            raise HTTPException(409, str(error)) from error
        return {"reviewed": queue.counts(conn)}


@router.delete("/{transaction_id}")
def undo(request: Request, transaction_id: int) -> dict:
    with request.app.state.scorer.pool.connection() as conn:
        queue.undo(conn, transaction_id)
        return {"reviewed": queue.counts(conn)}
