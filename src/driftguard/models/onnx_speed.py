"""Does ONNX give the same scores as the live model, and how much faster is it?"""

import time

import numpy as np
import polars as pl

from driftguard.config import Config
from driftguard.features.core import FEATURES
from driftguard.models.onnx_model import OnnxScorer, compare, convert, hard_rows
from driftguard.serving.scorer import LoadedModel


def milliseconds(work, repeats: int) -> dict:
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        work()
        times.append((time.perf_counter() - started) * 1000)
    middle, high = np.percentile(times, [50, 95])
    return {"median_ms": float(middle), "p95_ms": float(high)}


def measure(loaded: LoadedModel, cfg: Config, rows: int = 1_000_000) -> dict:
    model = loaded.model
    x = (
        pl.scan_parquet(cfg.processed_dir / "features.parquet")
        .select(model.scorer.features)
        .tail(rows)
        .collect()
        .to_numpy()
        .astype(np.float32)
    )
    started = time.perf_counter()
    fast = OnnxScorer(convert(model))
    result = {
        "conversion_seconds": time.perf_counter() - started,
        "latest_history": compare(model, fast, x),
        "hard_rows": compare(model, fast, hard_rows(model, 50_000)),
        "speed": {},
    }
    ways = {"xgboost": lambda part: model.predict_proba(part), "onnx": fast.probability}
    for size, repeats in ((1, 3000), (500, 500), (100_000, 5)):
        result["speed"][str(size)] = {
            name: milliseconds(lambda way=way, part=x[:size]: way(part), repeats)
            for name, way in ways.items()
        }
    values = tuple(map(float, dict(zip(model.scorer.features, x[0], strict=True)).values()))
    assert model.scorer.features == FEATURES  # `score` expects every feature, in this order
    both = {n: LoadedModel(model, loaded.version, n) for n in ways}
    result["one_answer_with_reasons"] = {
        name: milliseconds(lambda way=way: way.score(values), 2000) for name, way in both.items()
    }
    return result
