"""Rolling-window cosine-similarity monitor for per-layer gradient conflict detection.

Implements the *detection* half of PERSIST-MTP (Phase 2 proposal, Section 3.2).

For each selected Transformer block, this module tracks the cosine similarity
between the primary-head (offset +1) and auxiliary-head (offset +2) gradients
over a FIFO window and reports whether a layer is "persistently conflicted":
its window-mean cosine below a threshold ``tau`` for ``c`` consecutive checks.

The monitor is deliberately separate from the intervention so that detection can
be logged without projecting (condition F in the Phase 2 ablation table).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import torch


@dataclass
class LayerConflictState:
    """Running conflict state for one Transformer block."""

    window: deque[float] = field(default_factory=deque)
    window_mean: float = 1.0
    consecutive_below: int = 0
    is_conflicted: bool = False
    history: list[float] = field(default_factory=list)


class GradientConflictMonitor:
    """Monitor per-layer cosine similarity between primary and auxiliary gradients."""

    def __init__(
        self,
        selected_layers: Sequence[int],
        *,
        window: int = 50,
        threshold: float = 0.0,
        consecutive: int = 3,
        epsilon: float = 1e-12,
    ) -> None:
        if window < 1:
            raise ValueError("window must be at least 1")
        if consecutive < 1:
            raise ValueError("consecutive must be at least 1")

        self.selected_layers = list(selected_layers)
        self.window_size = int(window)
        self.threshold = float(threshold)
        self.consecutive = int(consecutive)
        self.epsilon = float(epsilon)
        self.states: dict[int, LayerConflictState] = {
            layer: LayerConflictState() for layer in self.selected_layers
        }
        self.check_count = 0

    @staticmethod
    @torch.no_grad()
    def cosine_similarity(
        g_primary: torch.Tensor, g_auxiliary: torch.Tensor, epsilon: float = 1e-12
    ) -> float:
        """Cosine similarity between two gradient tensors (flattened)."""

        g_p = g_primary.detach().reshape(-1).float()
        g_a = g_auxiliary.detach().reshape(-1).float()
        denom = float(g_p.norm() * g_a.norm()) + epsilon
        return float(torch.dot(g_p, g_a) / denom)

    def update(
        self,
        layer_gradients: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ) -> dict[int, bool]:
        """Record one check per layer and return which layers are conflicted.

        ``layer_gradients`` maps layer index to ``(g_primary, g_auxiliary)``.
        Returns ``{layer: is_persistently_conflicted}``.
        """

        self.check_count += 1
        conflicted: dict[int, bool] = {}

        for layer in self.selected_layers:
            if layer not in layer_gradients:
                continue
            g_p, g_a = layer_gradients[layer]
            c = self.cosine_similarity(g_p, g_a, epsilon=self.epsilon)

            state = self.states[layer]
            state.history.append(c)
            state.window.append(c)
            if len(state.window) > self.window_size:
                state.window.popleft()
            state.window_mean = sum(state.window) / len(state.window)

            if state.window_mean < self.threshold:
                state.consecutive_below += 1
            else:
                state.consecutive_below = 0

            state.is_conflicted = state.consecutive_below >= self.consecutive
            conflicted[layer] = state.is_conflicted

        return conflicted

    def report(self) -> dict[int, dict]:
        """Return a serialisable snapshot of every tracked layer."""

        return {
            layer: {
                "window_mean": state.window_mean,
                "consecutive_below": state.consecutive_below,
                "is_conflicted": state.is_conflicted,
                "n_checks": len(state.history),
                "latest_cosine": state.history[-1] if state.history else None,
            }
            for layer, state in self.states.items()
        }

    def reset(self) -> None:
        """Clear all rolling state (e.g. between epochs or ablations)."""

        for state in self.states.values():
            state.window.clear()
            state.consecutive_below = 0
            state.is_conflicted = False
            state.history.clear()
        self.check_count = 0
