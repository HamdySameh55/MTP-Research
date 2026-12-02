"""Unit tests for target construction and multi-head objectives."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from models.objectives import (
    build_mtp_targets,
    causal_lm_loss,
    mtp_loss,
    per_head_cross_entropy,
)


def test_shifted_targets_match_notebook() -> None:
    labels = torch.tensor([[10, 11, 12, 13, 14]])
    t1, t2 = build_mtp_targets(labels, k=2)
    assert t1.tolist() == [[11, 12, 13, 14, -100]]
    assert t2.tolist() == [[12, 13, 14, -100, -100]]


def test_masking_and_padding_propagation() -> None:
    labels = torch.tensor([[1, 2, 3, 4, 5, 6]])
    targets = build_mtp_targets(labels, k=3)
    for offset, target in enumerate(targets, start=1):
        assert (target[:, -offset:] == -100).all()
        assert (target[:, :-offset] != -100).all()

    padded = torch.tensor([[7, 8, -100, -100]])
    t1, t2 = build_mtp_targets(padded, k=2)
    assert t1.tolist() == [[8, -100, -100, -100]]
    assert t2.tolist() == [[-100, -100, -100, -100]]


def test_invalid_target_inputs() -> None:
    with pytest.raises(ValueError):
        build_mtp_targets(torch.tensor([1, 2, 3]), k=2)
    with pytest.raises(ValueError):
        build_mtp_targets(torch.tensor([[1, 2, 3]]), k=0)


def test_per_head_cross_entropy_and_weighted_loss() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 11, requires_grad=True)
    input_ids = torch.randint(0, 11, (2, 6))
    targets = build_mtp_targets(input_ids, k=2)

    manual = [
        F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets[0].reshape(-1),
            ignore_index=-100,
        ),
        F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets[1].reshape(-1),
            ignore_index=-100,
        ),
    ]
    losses = per_head_cross_entropy([logits, logits], input_ids)
    assert losses[0].item() == pytest.approx(manual[0].item(), rel=1e-6)
    assert losses[1].item() == pytest.approx(manual[1].item(), rel=1e-6)

    weighted = mtp_loss([logits, logits], input_ids, [1.0, 0.5])
    expected = manual[0] + 0.5 * manual[1]
    assert weighted.item() == pytest.approx(expected.item(), rel=1e-6)


def test_mtp_loss_validation_errors() -> None:
    logits = torch.randn(1, 5, 7)
    input_ids = torch.randint(0, 7, (1, 5))
    with pytest.raises(ValueError):
        mtp_loss([logits], input_ids, [1.0, 0.5])
    with pytest.raises(ValueError):
        mtp_loss([logits], input_ids, [])
    with pytest.raises(ValueError):
        per_head_cross_entropy([logits], input_ids[:, :1])


def test_causal_lm_loss_matches_manual_shift() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 9)
    input_ids = torch.randint(0, 9, (2, 6))
    expected = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, 9),
        input_ids[:, 1:].reshape(-1),
    )
    actual = causal_lm_loss(logits, input_ids)
    assert actual.item() == pytest.approx(expected.item(), rel=1e-6)
