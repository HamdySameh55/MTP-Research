"""Verify that the archived result files are internally consistent and intact.

The expected values are the authoritative values recorded in the Phase 1
backup artifacts.  These tests fail if a result file is edited, rounded, or
silently replaced without updating the audit trail.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

AUTHORITATIVE = {
    "base_validation": {
        "loss": 3.199965056335034,
        "perplexity": 24.531672955571043,
        "top1_acc": 0.4111924769907963,
        "train_time_s": 289.5,
        "peak_mem_GB": 5.04,
    },
    "mtp_validation": {
        "loss": 3.255976166833921,
        "perplexity": 25.9449287554967,
        "top1_acc": 0.40628651460584236,
        "train_time_s": 349.0,
        "peak_mem_GB": 6.77,
    },
    "base_test": {
        "loss": 3.1836995344665024,
        "perplexity": 24.13588010736652,
        "top1_acc": 0.4155116721666405,
    },
    "mtp_test": {
        "loss": 3.239812584163786,
        "perplexity": 25.528936771942675,
        "top1_acc": 0.4104237598868577,
    },
}


def load(name: str) -> dict[str, float]:
    with open(RESULTS / name, encoding="utf-8") as handle:
        return json.load(handle)


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("base_results.json", AUTHORITATIVE["base_validation"]),
        ("mtp_results.json", AUTHORITATIVE["mtp_validation"]),
        ("base_test_results.json", AUTHORITATIVE["base_test"]),
        ("mtp_test_results.json", AUTHORITATIVE["mtp_test"]),
    ],
)
def test_result_json_matches_authoritative_values(filename: str, expected: dict[str, float]) -> None:
    actual = load(filename)
    assert actual == expected


@pytest.mark.parametrize(
    "filename",
    ["base_results.json", "mtp_results.json", "base_test_results.json", "mtp_test_results.json"],
)
def test_perplexity_is_exp_of_loss(filename: str) -> None:
    metrics = load(filename)
    assert metrics["perplexity"] == pytest.approx(math.exp(metrics["loss"]), rel=0, abs=1e-12)


def test_model_comparison_csv_matches_json() -> None:
    with open(RESULTS / "model_comparison.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["Model"] for row in rows] == ["Base NTP", "Standard MTP"]

    base_val = load("base_results.json")
    mtp_val = load("mtp_results.json")
    base_test = load("base_test_results.json")
    mtp_test = load("mtp_test_results.json")
    assert float(rows[0]["Val Loss"]) == base_val["loss"]
    assert float(rows[0]["Val PPL"]) == base_val["perplexity"]
    assert float(rows[0]["Val Accuracy"]) == base_val["top1_acc"]
    assert float(rows[0]["Test Loss"]) == base_test["loss"]
    assert float(rows[0]["Test PPL"]) == base_test["perplexity"]
    assert float(rows[0]["Test Accuracy"]) == base_test["top1_acc"]
    assert float(rows[0]["Training Time (s)"]) == base_val["train_time_s"]
    assert float(rows[0]["Peak GPU Memory (GB)"]) == base_val["peak_mem_GB"]
    assert float(rows[1]["Val Loss"]) == mtp_val["loss"]
    assert float(rows[1]["Val PPL"]) == mtp_val["perplexity"]
    assert float(rows[1]["Val Accuracy"]) == mtp_val["top1_acc"]
    assert float(rows[1]["Test Loss"]) == mtp_test["loss"]
    assert float(rows[1]["Test PPL"]) == mtp_test["perplexity"]
    assert float(rows[1]["Test Accuracy"]) == mtp_test["top1_acc"]
    assert float(rows[1]["Training Time (s)"]) == mtp_val["train_time_s"]
    assert float(rows[1]["Peak GPU Memory (GB)"]) == mtp_val["peak_mem_GB"]


def test_headline_relative_differences() -> None:
    """Pin the derived numbers used in the paper and README."""

    base_val = load("base_results.json")
    mtp_val = load("mtp_results.json")
    base_test = load("base_test_results.json")
    mtp_test = load("mtp_test_results.json")

    assert (mtp_val["loss"] - base_val["loss"]) / base_val["loss"] * 100 == pytest.approx(
        1.750366316907131, abs=1e-12
    )
    assert (mtp_val["perplexity"] - base_val["perplexity"]) / base_val["perplexity"] * 100 == pytest.approx(
        5.760943423977585, abs=1e-12
    )
    assert (base_val["top1_acc"] - mtp_val["top1_acc"]) * 100 == pytest.approx(0.49059623849539435, abs=1e-12)
    assert (mtp_test["loss"] - base_test["loss"]) / base_test["loss"] * 100 == pytest.approx(
        1.7625108490863424, abs=1e-12
    )
    assert (mtp_test["perplexity"] - base_test["perplexity"]) / base_test["perplexity"] * 100 == pytest.approx(
        5.771725159303299, abs=1e-12
    )
    assert (base_test["top1_acc"] - mtp_test["top1_acc"]) * 100 == pytest.approx(0.508791227978278, abs=1e-12)
    assert (mtp_val["train_time_s"] - base_val["train_time_s"]) / base_val["train_time_s"] * 100 == pytest.approx(
        20.552677029360964, abs=1e-12
    )
    assert (mtp_val["peak_mem_GB"] - base_val["peak_mem_GB"]) / base_val["peak_mem_GB"] * 100 == pytest.approx(
        34.325396825396815, abs=1e-12
    )
