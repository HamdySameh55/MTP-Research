"""Selective gradient projection for PERSIST-MTP (Phase 2, Section 3.3).

Implements the *intervention* half of PERSIST-MTP. When a shared Transformer
block is persistently conflicted, the auxiliary gradient is projected onto the
normal plane of the primary gradient (PCGrad-style), but only when their current
dot product is negative. The primary gradient is never modified.

This is asymmetric (auxiliary gradient only), layer-selective, and
persistence-gated -- it is *not* CAGrad or GradNorm, and the difference from
plain PCGrad is that projection happens only after sustained conflict.
"""

from __future__ import annotations

from typing import Sequence

import torch

from models.gradient_monitor import GradientConflictMonitor


def project_auxiliary_gradient(
    g_primary: torch.Tensor,
    g_auxiliary: torch.Tensor,
    *,
    project_if_negative_dot: bool = True,
    epsilon: float = 1e-12,
) -> torch.Tensor:
    """Project ``g_auxiliary`` onto the normal plane of ``g_primary``.

    If ``g_auxiliary · g_primary < 0`` (or ``project_if_negative_dot`` is
    ``False``), returns the component of ``g_auxiliary`` orthogonal to
    ``g_primary``::

        g_a - (g_a · g_p / ||g_p||^2) * g_p

    Otherwise returns ``g_auxiliary`` unchanged.
    """

    g_p = g_primary.detach()
    g_a = g_auxiliary.detach()
    dot = float(torch.dot(g_a.reshape(-1), g_p.reshape(-1)))

    if project_if_negative_dot and dot >= 0:
        return g_auxiliary

    norm_sq = float(torch.dot(g_p.reshape(-1), g_p.reshape(-1))) + epsilon
    coefficient = dot / norm_sq
    return g_auxiliary - coefficient * g_primary


def sign_mask_auxiliary_gradient(
    g_primary: torch.Tensor,
    g_auxiliary: torch.Tensor,
) -> torch.Tensor:
    """Zero auxiliary-gradient entries that oppose ``g_primary`` in sign space.

    Keeps auxiliary components only where they push the shared parameter in the
    same direction as the primary gradient, preventing sign flips in Adam-style
    coordinate updates (condition I ablation).
    """

    g_p = g_primary.detach()
    g_a = g_auxiliary.detach()
    same_sign = (g_p >= 0) == (g_a >= 0)
    return g_auxiliary * same_sign.to(g_auxiliary.dtype)


def combine_gradients(
    g_primary: torch.Tensor,
    g_auxiliary: torch.Tensor,
    *,
    auxiliary_weight: float = 0.5,
    project: bool = False,
    sign_mask: bool = False,
) -> torch.Tensor:
    """Return ``g_primary + lambda * g_auxiliary``, optionally projecting or sign-masking first."""

    if sign_mask:
        g_auxiliary = sign_mask_auxiliary_gradient(g_primary, g_auxiliary)
    elif project:
        g_auxiliary = project_auxiliary_gradient(g_primary, g_auxiliary)
    return g_primary + auxiliary_weight * g_auxiliary


class PersistentProjection:
    """Apply selective, persistence-gated projection to a set of layers.

    Given per-layer primary and auxiliary gradients, this projects only the
    auxiliary contribution of layers flagged as persistently conflicted by the
    monitor. Layers that are not conflicted keep the ordinary combined gradient.
    """

    def __init__(
        self,
        selected_layers: Sequence[int],
        monitor: GradientConflictMonitor,
        *,
        auxiliary_weight: float = 0.5,
    ) -> None:
        self.selected_layers = list(selected_layers)
        self.monitor = monitor
        self.auxiliary_weight = float(auxiliary_weight)
        self.projection_events: dict[int, int] = {layer: 0 for layer in self.selected_layers}

    @torch.no_grad()
    def __call__(
        self,
        layer_gradients: dict[int, tuple[torch.Tensor, torch.Tensor]],
        *,
        auxiliary_weight: float | None = None,
    ) -> dict[int, torch.Tensor]:
        """Return combined gradients ``g_p + lambda * g_a`` per layer.

        Conflict status is updated from the monitor inside this call. Layers
        flagged as persistently conflicted receive the projected auxiliary
        gradient when the current dot product is negative; every other layer
        keeps the ordinary combined gradient.
        """

        weight = self.auxiliary_weight if auxiliary_weight is None else float(auxiliary_weight)
        conflicted = self.monitor.update(layer_gradients)
        combined: dict[int, torch.Tensor] = {}

        for layer in self.selected_layers:
            if layer not in layer_gradients:
                continue
            g_p, g_a = layer_gradients[layer]
            dot = float(torch.dot(g_a.reshape(-1), g_p.reshape(-1)))
            if conflicted.get(layer, False) and dot < 0:
                g_a = project_auxiliary_gradient(g_p, g_a)
                self.projection_events[layer] += 1
            combined[layer] = g_p + weight * g_a

        return combined
