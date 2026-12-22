"""Hand-computed tests for the PERSIST-MTP selective projection logic.

These tests never download anything and run quickly on CPU. They verify the
projection formula against a hand-computed example and check edge cases
(positive dot product, zero gradient, orthogonal gradients).
"""

from __future__ import annotations

import torch

from models.gradient_monitor import GradientConflictMonitor
from models.projection import (
    PersistentProjection,
    combine_gradients,
    project_auxiliary_gradient,
)


def test_projection_removes_negative_parallel_component() -> None:
    """When g_a opposes g_p (dot < 0), projection removes the parallel part."""

    g_p = torch.tensor([1.0, 0.0])
    g_a = torch.tensor([-1.0, 2.0])  # dot = -1 < 0
    projected = project_auxiliary_gradient(g_p, g_a)

    # Expected: g_a - (g_a·g_p/||g_p||^2) * g_p = [-1, 2] - (-1/1) * [1, 0] = [0, 2]
    expected = torch.tensor([0.0, 2.0])
    assert torch.allclose(projected, expected, atol=1e-6)
    # The projected auxiliary is now orthogonal to the primary.
    assert abs(float(torch.dot(projected.reshape(-1), g_p.reshape(-1)))) < 1e-6


def test_no_projection_when_dot_positive() -> None:
    """When g_a aligns with g_p (dot > 0), the auxiliary gradient is unchanged."""

    g_p = torch.tensor([1.0, 0.0])
    g_a = torch.tensor([2.0, 3.0])  # dot = 2 > 0
    projected = project_auxiliary_gradient(g_p, g_a)
    assert torch.equal(projected, g_a)


def test_no_projection_when_dot_zero() -> None:
    """When dot == 0, no projection (the negative-dot condition is not met)."""

    g_p = torch.tensor([1.0, 0.0])
    g_a = torch.tensor([0.0, 5.0])  # dot = 0
    projected = project_auxiliary_gradient(g_p, g_a)
    assert torch.equal(projected, g_a)


def test_zero_primary_gradient_safe() -> None:
    """Zero primary gradient must not produce NaN (epsilon guard)."""

    g_p = torch.zeros(4)
    g_a = torch.tensor([1.0, 2.0, 3.0, 4.0])
    projected = project_auxiliary_gradient(g_p, g_a)
    assert torch.all(torch.isfinite(projected))


def test_combine_gradients_applies_weight() -> None:
    """combine_gradients returns g_p + lambda * g_a (projected when requested)."""

    g_p = torch.tensor([1.0, 0.0])
    g_a = torch.tensor([-1.0, 2.0])  # will be projected to [0, 2]
    combined = combine_gradients(g_p, g_a, auxiliary_weight=0.5, project=True)
    expected = g_p + 0.5 * torch.tensor([0.0, 2.0])  # [1.0, 1.0]
    assert torch.allclose(combined, expected, atol=1e-6)

    combined_no_project = combine_gradients(g_p, g_a, auxiliary_weight=0.5, project=False)
    expected_no_project = g_p + 0.5 * g_a  # [0.5, 1.0]
    assert torch.allclose(combined_no_project, expected_no_project, atol=1e-6)


def test_persistent_projection_counts_only_negative_dot_projection() -> None:
    """Projection events are counted only when the auxiliary gradient is actually projected."""

    # threshold=1.5 + consecutive=1 => the layer is flagged conflicted immediately.
    monitor = GradientConflictMonitor([0], window=5, threshold=1.5, consecutive=1)
    projector = PersistentProjection([0], monitor, auxiliary_weight=0.5)

    g_p = torch.tensor([1.0, 0.0])
    g_a_aligned = torch.tensor([2.0, 3.0])  # dot > 0: conflicted but no projection
    projector({0: (g_p, g_a_aligned)})
    assert monitor.states[0].is_conflicted is True
    assert projector.projection_events[0] == 0

    g_a_opposed = torch.tensor([-1.0, 2.0])  # dot < 0: projected
    combined = projector({0: (g_p, g_a_opposed)})
    assert projector.projection_events[0] == 1
    expected = g_p + 0.5 * torch.tensor([0.0, 2.0])
    assert torch.allclose(combined[0], expected, atol=1e-6)
