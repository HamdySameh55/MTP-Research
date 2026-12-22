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


def test_separate_head_offsets_are_distinct_in_multi_head_outputs() -> None:
    """Head 1 must be scored on +1 targets and head 2 on +2 targets.

    Regression guard for the earlier training-loop bug where calling
    ``per_head_cross_entropy([outputs[1]], batch)`` built a k=1 target set and
    silently trained the +2 head on the +1 target.
    """

    input_ids = torch.tensor([[1, 2, 3, 4, 5]])
    vocab = 6
    logits_plus1 = torch.full((1, 5, vocab), -10.0)
    logits_plus2 = torch.full((1, 5, vocab), -10.0)
    for pos in range(4):  # +1 target positions 0..3
        logits_plus1[0, pos, input_ids[0, pos + 1]] = 10.0
    for pos in range(3):  # +2 target positions 0..2
        logits_plus2[0, pos, input_ids[0, pos + 2]] = 10.0

    loss_plus1, loss_plus2 = per_head_cross_entropy([logits_plus1, logits_plus2], input_ids)
    assert float(loss_plus1) < 1e-3
    assert float(loss_plus2) < 1e-3

    # If the second head were (incorrectly) scored against +1, its loss would be large.
    wrong_loss = per_head_cross_entropy([logits_plus1, logits_plus1], input_ids)[1]
    assert float(wrong_loss) > 1.0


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
