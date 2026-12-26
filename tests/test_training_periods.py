from dataclasses import replace
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from driftguard.config import load_config
from driftguard.models.train import make_parts


@pytest.fixture
def cfg(split):
    base = load_config(Path("configs/base.yaml"))
    training = replace(
        base.training, tune_start=datetime(2020, 4, 1), calibrate_start=datetime(2020, 5, 15)
    )
    return replace(base, split=split, training=training)


def test_parts_never_overlap_and_respect_label_delay(prepared, cfg):
    parts = make_parts(*prepared, cfg)
    ends = [cfg.training.tune_start, cfg.training.calibrate_start, cfg.split.valid_start]
    for name, end in zip(("fit", "tune", "calibrate"), ends, strict=True):
        assert parts[name].rows["event_time"].max() <= end - cfg.label_delay
    assert parts["fit_and_tune"].rows["event_time"].max() < cfg.training.calibrate_start
    assert parts["calibrate"].rows["event_time"].min() >= cfg.training.calibrate_start
    assert parts["valid"].rows["event_time"].min() >= cfg.split.valid_start
    ids = pl.concat([parts[n].rows["transaction_id"] for n in ("fit", "tune", "calibrate")])
    assert ids.is_unique().all()


def test_training_dates_must_be_in_order(cfg):
    with pytest.raises(ValueError, match="in order"):
        replace(cfg, training=replace(cfg.training, tune_start=cfg.training.calibrate_start))
