"""The fraud model as one ONNX file: trees and calibration together.

ONNX is a common format for models. ONNX Runtime runs it without scikit-learn or XGBoost, and with
much less work per call. SHAP reasons still need XGBoost, because ONNX cannot explain itself.
"""

import json

import numpy as np
import onnxruntime
from onnx import ModelProto, TensorProto, helper
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType

from driftguard.models.fraud_model import FraudModel

OPSET = 15
TOLERANCE = 1e-5  # largest accepted difference in probability


# The threshold is always the exact score of some payment. Its ONNX score can be a hair lower, so
# the limit is lowered by 0.001% of its value, or payments right on the line would change side.
ROUNDING = 1e-5


def limit(threshold: float) -> float:
    return threshold * (1 - ROUNDING)


class MismatchError(ValueError):
    """The converted model does not agree with the original."""


def convert(model: FraudModel) -> ModelProto:
    features = len(model.scorer.features)
    converted = convert_xgboost(
        model.scorer.model_,
        initial_types=[("x", FloatTensorType([None, features]))],
        target_opset=OPSET,
    )
    graph = converted.graph
    trees = graph.node[0]
    for setting in trees.attribute:
        if setting.name == "post_transform":
            setting.s = b"NONE"  # raw scores, because calibration starts from those
    raw = trees.output[1]  # two columns: minus the raw score, and the raw score
    slope, start = float(model.calibrator_.coef_[0, 0]), float(model.calibrator_.intercept_[0])
    graph.initializer.extend(
        [
            helper.make_tensor("column", TensorProto.INT64, [], [1]),
            helper.make_tensor("slope", TensorProto.DOUBLE, [], [slope]),
            helper.make_tensor("start", TensorProto.DOUBLE, [], [start]),
        ]
    )
    graph.node.extend(
        [
            helper.make_node("Gather", [raw, "column"], ["margin32"], axis=1),
            helper.make_node("Cast", ["margin32"], ["margin"], to=TensorProto.DOUBLE),
            helper.make_node("Mul", ["margin", "slope"], ["scaled"]),
            helper.make_node("Add", ["scaled", "start"], ["shifted"]),
            helper.make_node("Sigmoid", ["shifted"], ["probability"]),
        ]
    )
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info("probability", TensorProto.DOUBLE, [None]))
    if not any(o.domain == "" for o in converted.opset_import):
        converted.opset_import.append(helper.make_opsetid("", OPSET))
    return converted


class OnnxScorer:
    def __init__(self, converted: ModelProto, threads: int = 1):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads  # the service handles requests side by side instead
        self.session = onnxruntime.InferenceSession(
            converted.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )

    def probability(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(["probability"], {"x": np.asarray(x, np.float32)})[0]


def hard_rows(model: FraudModel, count: int = 5000, seed: int = 0) -> np.ndarray:
    """Rows built from the values where the trees split, some missing: where mistakes would show."""
    rng = np.random.default_rng(seed)
    names = model.scorer.features
    splits: dict[int, list[float]] = {i: [0.0, 1.0] for i in range(len(names))}

    def walk(node: dict) -> None:
        if "children" in node:
            splits[int(node["split"].removeprefix("f"))].append(node["split_condition"])
            for child in node["children"]:
                walk(child)

    for tree in model.scorer.model_.get_booster().get_dump(dump_format="json"):
        walk(json.loads(tree))
    x = np.stack([rng.choice(np.float32(splits[i]), count) for i in splits], axis=1)
    nudge = rng.integers(-1, 2, x.shape)  # exactly on a split, or the nearest number beside it
    x = np.where(nudge == 0, x, np.nextafter(x, np.float32(np.inf) * np.sign(nudge + 0.5)))
    x[rng.random(x.shape) < 0.05] = np.nan
    return x.astype(np.float32)


def compare(model: FraudModel, fast: OnnxScorer, x: np.ndarray) -> dict:
    old, new = model.predict_proba(x)[:, 1], fast.probability(x)
    return {
        "rows": len(x),
        "largest_difference": float(np.abs(old - new).max()),
        "different_decisions": int(
            ((old >= model.threshold_) != (new >= limit(model.threshold_))).sum()
        ),
    }


def checked(model: FraudModel) -> OnnxScorer:
    """Convert, then refuse to continue if the two versions disagree."""
    fast = OnnxScorer(convert(model))
    found = compare(model, fast, hard_rows(model))
    if found["largest_difference"] > TOLERANCE or found["different_decisions"]:
        raise MismatchError(f"The ONNX model does not match the original: {found}")
    return fast
