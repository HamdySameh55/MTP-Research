"""Metric-accounting tests, including padding and token weighting."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from evaluation.metrics import MetricAccumulator, shift_for_next_token


def test_metric_accumulator_matches_manual_values() -> None:
    torch.manual_seed(1)
    logits = torch.randn(2, 5, 13)
    targets = torch.tensor(
        [
            [1, 2, 3, 4, 5],
            [6, 7, -100, -100, -100],
        ]
    )
    accumulator = MetricAccumulator()
    accumulator.update(logits, targets)
    metrics = accumulator.compute()

    valid = targets != -100
    flat_logits = logits.reshape(-1, 13)[valid.reshape(-1)]
    flat_targets = targets.reshape(-1)[valid.reshape(-1)]
    expected_loss = F.cross_entropy(flat_logits, flat_targets, reduction="sum").item() / valid.sum().item()
    expected_correct = (flat_logits.argmax(dim=-1) == flat_targets).sum().item()
    expected_accuracy = expected_correct / valid.sum().item()

    assert metrics["loss"] == pytest.approx(expected_loss, rel=1e-6)
    assert metrics["perplexity"] == pytest.approx(math.exp(expected_loss), rel=1e-6)
    assert metrics["top1_acc"] == pytest.approx(expected_accuracy, rel=1e-12)


def test_metric_accumulator_multiple_batches_are_token_weighted() -> None:
    accumulator = MetricAccumulator()
    logits_a = torch.zeros(1, 2, 4)
    logits_a[0, 0, 1] = 10.0
    logits_a[0, 1, 2] = 10.0
    accumulator.update(logits_a, torch.tensor([[1, 2]]))

    logits_b = torch.zeros(1, 4, 4)
    logits_b[0, 0, 3] = 10.0
    overall = accumulator.compute()
    assert overall["top1_acc"] == pytest.approx(1.0)
    assert overall["perplexity"] > 1.0


def test_shift_for_next_token() -> None:
    logits = torch.randn(2, 6, 7)
    ids = torch.randint(0, 7, (2, 6))
    shifted_logits, targets = shift_for_next_token(logits, ids)
    assert shifted_logits.shape == (2, 5, 7)
    assert targets.shape == (2, 5)
    assert torch.equal(targets, ids[:, 1:])


def test_empty_accumulator_raises() -> None:
    with pytest.raises(ValueError):
        MetricAccumulator().compute()
