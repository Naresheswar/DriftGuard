"""Run every command from CSV to reports on generated data."""

import json
import sys
from pathlib import Path

import pytest
import yaml
from fake_data import fake_raw

from driftguard.cli import main
from driftguard.config import load_config


@pytest.fixture
def config(tmp_path):
    with open("configs/base.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["dataset_label"] = "GENERATED TEST DATA"
    cfg["paths"] = {
        "raw_csv": str(tmp_path / "raw.csv"),
        "processed_dir": str(tmp_path / "processed"),
        "reports_dir": str(tmp_path / "reports"),
    }
    cfg["evaluation"]["bootstrap_samples"] = 5
    cfg["training"]["optuna_trials"] = 2
    cfg["mlflow"]["tracking_uri"] = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    cfg["mlflow"]["artifact_dir"] = str(tmp_path / "mlartifacts")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def run(monkeypatch, command, config):
    monkeypatch.setattr(sys, "argv", ["driftguard", "--config", str(config), command])
    main()


def test_full_pipeline(config, tmp_path, monkeypatch):
    fake_raw(8000, 30, 2, "2014-06-01", "2020-02-01").write_csv(tmp_path / "raw.csv")
    for command in ("prepare", "profile", "audit", "baseline", "features", "train"):
        run(monkeypatch, command, config)
    report = json.loads((tmp_path / "reports" / "baseline.json").read_text())
    assert report["dataset"] == "GENERATED TEST DATA"
    assert set(report["rules"]) == {"amount_only", "amount_vs_usual"}
    trained = json.loads((tmp_path / "reports" / "models.json").read_text())["models"]
    assert set(trained) == {
        "merchant_lookup", "rule", "logistic", "logistic_mcc", "xgboost", "xgboost_mcc",
    }  # fmt: skip


def test_profile_output_is_plain_ascii(config, tmp_path, monkeypatch, capsys):
    fake_raw(3000, 30, 2, "2014-06-01", "2020-02-01").write_csv(tmp_path / "raw.csv")
    run(monkeypatch, "prepare", config)
    run(monkeypatch, "profile", config)
    assert "transactions" in (output := capsys.readouterr().out)
    assert output.isascii()


def test_missing_dataset_gives_a_clear_message(config, monkeypatch):
    with pytest.raises(SystemExit, match="Get the data"):
        run(monkeypatch, "prepare", config)


def test_demo_settings_keep_every_limit_and_rule(monkeypatch):
    for name in ("POSTGRES_URL", "REDIS_URL"):  # set inside the container
        monkeypatch.delenv(f"DRIFTGUARD_{name}", raising=False)
    base, demo = load_config(Path("configs/base.yaml")), load_config(Path("configs/demo.yaml"))
    assert demo.lifecycle == base.lifecycle
    assert demo.monitoring == base.monitoring
    assert "GENERATED" in demo.dataset_label
    # The demo must never write where the real results are.
    assert demo.serving.postgres_url != base.serving.postgres_url
    assert demo.serving.redis_url != base.serving.redis_url
    assert demo.mlflow.tracking_uri != base.mlflow.tracking_uri
    assert demo.reports_dir != base.reports_dir


def test_addresses_can_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("DRIFTGUARD_API_URL", "http://api:8000")
    assert load_config(Path("configs/base.yaml")).serving.api_url == "http://api:8000"
