"""Turn SHAP values into short explanations."""

import math

DAYS = ("", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def describe(feature: str, value: float) -> str:
    if math.isnan(value):
        return f"Not enough history to know {feature.replace('_', ' ')}"
    yes = value == 1
    texts = {
        "amount": f"Amount is ${value:,.2f}",
        "amount_vs_usual": f"Amount is {value:.1f}x this customer's average",
        "amount_z": f"Amount is {value:+.1f} standard deviations from usual",
        "tx_last_hour": f"{value:.0f} other transactions in the last hour",
        "spend_last_hour": f"${value:,.2f} already spent in the last hour",
        "minutes_since_last": f"{value:,.0f} minutes since the last transaction",
        "is_new_merchant": "First payment to this merchant" if yes else "Known merchant",
        "is_new_location": "First payment in this location" if yes else "Not a new location",
        "is_online": "Online payment" if yes else "In-person payment",
        "is_chip": "Chip payment" if yes else "Not a chip payment",
        "hour": f"Time of day is {value:02.0f}:00-{value:02.0f}:59",
        "weekday": f"Day is {DAYS[int(value)]}" if feature == "weekday" else "",
        "mcc": f"Merchant category code {value:.0f}",
    }
    return texts[feature]


def top_reasons(features: dict[str, float], contributions: dict[str, float]) -> list[dict]:
    """The 3 features that moved this score most, in either direction."""
    strongest = sorted(contributions, key=lambda name: -abs(contributions[name]))[:3]
    return [
        {
            "feature": name,
            "value": None if math.isnan(features[name]) else features[name],
            "effect": "raises risk" if contributions[name] > 0 else "lowers risk",
            "contribution": contributions[name],
            "text": describe(name, features[name]),
        }
        for name in strongest
    ]
