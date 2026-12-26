"""Split one features message into the rows of each Feast table."""


def tables(messages: list[dict]) -> dict[str, list[dict]]:
    history, merchants, places = [], [], []
    for m in messages:
        base = {"customer_id": m["customer_id"], "recorded_at": m["history"]["recorded_at"]}
        history.append({**base, **m["history"]})
        merchants.append({**base, "merchant_id": m["merchant_id"], "merchant_seen": 1})
        if m["channel"] != "Online Transaction":
            place = f"{m['city']}|{m['state'] or ''}"
            places.append({**base, "place": place, "place_seen": 1})
    return {"customer_history": history, "customer_merchant": merchants, "customer_place": places}
