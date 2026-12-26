import math

import pytest

from driftguard.features.core import FEATURES
from driftguard.serving.reasons import describe, top_reasons


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("value", [0.0, 1.0, math.nan])
def test_every_feature_has_words(feature, value):
    assert describe(feature, value)


def test_strongest_three_are_chosen_in_either_direction():
    values = {"amount": 50.0, "hour": 3.0, "is_online": 1.0, "is_chip": 0.0}
    effects = {"amount": 0.1, "hour": -2.0, "is_online": 1.5, "is_chip": 0.4}
    got = top_reasons(values, effects)
    assert [r["feature"] for r in got] == ["hour", "is_online", "is_chip"]
    assert [r["effect"] for r in got] == ["lowers risk", "raises risk", "raises risk"]
    assert got[0]["text"] == "Time of day is 03:00-03:59"
