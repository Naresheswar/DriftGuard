import numpy as np
import pytest

from driftguard.features.batch import build_features
from driftguard.features.core import FEATURES
from driftguard.models import onnx_model
from driftguard.models.onnx_model import MismatchError, OnnxScorer, checked, compare, convert
from driftguard.serving.scorer import LoadedModel


def test_scores_match_on_real_rows_and_on_the_edges_of_the_trees(loaded, prepared):
    x = build_features(prepared[0]).select(FEATURES).to_numpy().astype(np.float32)
    fast = OnnxScorer(convert(loaded.model))
    for rows in (x, onnx_model.hard_rows(loaded.model)):
        found = compare(loaded.model, fast, rows)
        assert found["largest_difference"] < 1e-6
        assert found["different_decisions"] == 0


def test_a_wrong_conversion_is_refused(loaded, monkeypatch):
    def broken(model):
        converted = convert(model)
        weights = next(a for a in converted.graph.node[0].attribute if a.name == "class_weights")
        weights.floats[0] += 0.5
        return converted

    monkeypatch.setattr(onnx_model, "convert", broken)
    with pytest.raises(MismatchError):
        checked(loaded.model)


def test_service_gives_the_same_answer_with_both_engines(loaded, prepared):
    rows = build_features(prepared[0]).select(FEATURES).head(300).rows()
    fast = LoadedModel(loaded.model, "test-1", "onnx")
    for old, new in zip(loaded.score_many(rows, True), fast.score_many(rows, True), strict=True):
        assert new.pop("score") == pytest.approx(old.pop("score"), abs=1e-6)
        assert new == old
    assert fast.probability(rows[0]) == pytest.approx(loaded.probability(rows[0]), abs=1e-6)
    with pytest.raises(ValueError, match="Unknown engine"):
        LoadedModel(loaded.model, "test-1", "magic")
