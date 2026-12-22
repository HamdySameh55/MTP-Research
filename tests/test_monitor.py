"""Tests for the GradientConflictMonitor: window, mean, and persistence logic.

These tests never download anything and run quickly on CPU. They verify the
rolling-window mean, the consecutive-below-threshold counter, and the
conflict activation/release rules from Phase 2 proposal Section 3.2.
"""

from __future__ import annotations

import torch

from models.gradient_monitor import GradientConflictMonitor, LayerConflictState


def _fake_grads(cosine: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return two 1-D gradient tensors with the requested cosine similarity."""

    g_p = torch.tensor([1.0, 0.0])
    # Build g_a so that cosine(g_p, g_a) == cosine: g_a = cosine * g_p + orthogonal
    orth = torch.tensor([0.0, 1.0])
    g_a = cosine * g_p + (1.0 - cosine**2) ** 0.5 * orth
    return g_p, g_a


def test_window_mean_and_consecutive_counter() -> None:
    monitor = GradientConflictMonitor([0], window=3, threshold=0.0, consecutive=2)

    # Step 1: cosine = -0.5 -> below threshold, consecutive=1, not conflicted yet
    result = monitor.update({0: _fake_grads(-0.5)})
    assert result[0] is False
    assert monitor.states[0].consecutive_below == 1

    # Step 2: cosine = -0.5 -> below threshold, consecutive=2, conflicted
    result = monitor.update({0: _fake_grads(-0.5)})
    assert result[0] is True
    assert monitor.states[0].consecutive_below == 2

    # Step 3: cosine = +0.5 -> above threshold, counter resets, not conflicted
    result = monitor.update({0: _fake_grads(0.5)})
    assert result[0] is False
    assert monitor.states[0].consecutive_below == 0


def test_rolling_window_drops_old_values() -> None:
    monitor = GradientConflictMonitor([0], window=2, threshold=0.0, consecutive=2)

    monitor.update({0: _fake_grads(-0.5)})  # window: [-0.5]
    monitor.update({0: _fake_grads(-0.5)})  # window: [-0.5, -0.5], conflicted
    assert monitor.states[0].is_conflicted is True

    monitor.update({0: _fake_grads(0.9)})  # window: [-0.5, 0.9], mean=0.2 > 0
    assert monitor.states[0].is_conflicted is False
    assert monitor.states[0].consecutive_below == 0


def test_conflict_release_when_mean_rises_above_threshold() -> None:
    monitor = GradientConflictMonitor([0], window=3, threshold=0.0, consecutive=2)

    for _ in range(3):
        monitor.update({0: _fake_grads(-0.5)})  # conflicted
    assert monitor.states[0].is_conflicted is True

    # Push the window mean above zero with positives; persistence counter resets.
    for _ in range(3):
        monitor.update({0: _fake_grads(0.5)})
    assert monitor.states[0].is_conflicted is False


def test_threshold_negative_requires_stronger_conflict() -> None:
    monitor = GradientConflictMonitor([0], window=2, threshold=-0.2, consecutive=2)

    monitor.update({0: _fake_grads(-0.1)})  # mean -0.1, not below -0.2
    assert monitor.states[0].is_conflicted is False

    monitor.update({0: _fake_grads(-0.5)})  # mean -0.3, below -0.2, consecutive=2
    assert monitor.states[0].is_conflicted is True


def test_report_is_serialisable() -> None:
    monitor = GradientConflictMonitor([0, 1], window=5, threshold=0.0, consecutive=3)
    monitor.update({0: _fake_grads(-0.5), 1: _fake_grads(0.5)})
    report = monitor.report()
    assert 0 in report and 1 in report
    assert "window_mean" in report[0]
    assert "is_conflicted" in report[0]
    assert "latest_cosine" in report[0]
    # JSON-serialisable
    import json

    json.dumps(report)


def test_reset_clears_state() -> None:
    monitor = GradientConflictMonitor([0], window=3, threshold=0.0, consecutive=2)
    monitor.update({0: _fake_grads(-0.5)})
    monitor.update({0: _fake_grads(-0.5)})
    assert monitor.states[0].is_conflicted is True

    monitor.reset()
    assert monitor.states[0].consecutive_below == 0
    assert monitor.states[0].is_conflicted is False
    assert monitor.states[0].window_mean == 1.0
    assert monitor.check_count == 0


def test_layer_conflict_state_defaults() -> None:
    state = LayerConflictState()
    assert state.window_mean == 1.0
    assert state.consecutive_below == 0
    assert state.is_conflicted is False
    assert state.history == []
