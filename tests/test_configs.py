"""Configuration and reference-metadata tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from training.common import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_all_configs_load() -> None:
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        config = load_config(path)
        assert isinstance(config, dict)
        assert config


def test_base_and_mtp_configs_match_the_notebook() -> None:
    base = load_config(ROOT / "configs" / "base_ntp.yaml")
    mtp = load_config(ROOT / "configs" / "standard_mtp.yaml")
    for config in (base, mtp):
        assert config["seed"] == 42
        assert config["data"]["block_size"] == 256
        assert config["training"]["batch_size"] == 8
        assert config["training"]["learning_rate"] == pytest.approx(5e-5)
        assert config["training"]["epochs"] == 1
    assert mtp["model"]["k"] == 2
    assert mtp["model"]["loss_weights"] == [1.0, 0.5]


def test_archived_reference_matches_result_jsons() -> None:
    reference = load_config(ROOT / "configs" / "archived_reference.yaml")["reference_results"]
    assert reference["base"]["validation"]["loss"] == 3.199965056335034
    assert reference["mtp"]["validation"]["loss"] == 3.255976166833921
    assert reference["base"]["test"]["perplexity"] == 24.13588010736652
    assert reference["mtp"]["test"]["perplexity"] == 25.528936771942675
    assert reference["base"]["train_time_s"] == 289.5
    assert reference["mtp"]["train_time_s"] == 349.0
