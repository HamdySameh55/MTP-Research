"""Standard multi-token prediction (MTP) model used in the Phase 1 experiment.

This is a faithful reconstruction of the final implementation in cell 6 of the
original notebook:

* one shared GPT-2 transformer backbone;
* the original language-model head for the +1 token;
* one residual auxiliary head per additional future offset;
* the same (tied) language-model projection applied to each head's hidden
  representation.

The obsolete cell-5 implementation (a plain ``Linear + GELU`` block without a
residual connection and without zero initialisation) is intentionally *not*
used.  See ``reports/Notebook_Audit.md`` for the audit trail.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel


class ResidualHead(nn.Module):
    """Zero-initialised residual projection for an auxiliary MTP head.

    ``h' = h + GELU(W h + b)``.  Because ``W`` and ``b`` are zero at
    initialisation, ``h' == h`` exactly at step 0.  This makes the auxiliary
    head initially equivalent to the primary head while still allowing it to
    learn a non-trivial transformation later.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.fc = nn.Linear(hidden_size, hidden_size)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + F.gelu(self.fc(hidden))


class GPT2MTP(nn.Module):
    """GPT-2 with ``k`` future-token prediction heads.

    Head 1 is the original language-model head and predicts offset ``+1``.
    Head ``i`` (for ``i >= 2``) applies a :class:`ResidualHead` to the shared
    hidden state and then reuses the same language-model projection to predict
    offset ``+i``.
    """

    def __init__(self, gpt2: GPT2LMHeadModel, k: int = 2) -> None:
        super().__init__()
        if k < 2:
            raise ValueError("Standard MTP requires at least two heads (k >= 2).")

        self.backbone = gpt2.transformer
        self.lm_head = gpt2.lm_head
        self.config = gpt2.config
        hidden_size = gpt2.config.n_embd
        self.extra = nn.ModuleList([ResidualHead(hidden_size) for _ in range(k - 1)])
        self.k = k
        self.tie_weights()

    @classmethod
    def from_pretrained(cls, model_name: str = "gpt2", k: int = 2, **kwargs) -> "GPT2MTP":
        """Load a fresh pretrained GPT-2 backbone and add ``k - 1`` heads."""

        return cls(GPT2LMHeadModel.from_pretrained(model_name, **kwargs), k=k)

    def tie_weights(self) -> None:
        """Tie the shared output projection to the token embedding matrix."""

        self.lm_head.weight = self.backbone.wte.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> list[torch.Tensor]:
        """Return one logits tensor per head, each of shape ``[B, T, V]``."""

        hidden = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        ).last_hidden_state

        outputs: list[torch.Tensor] = [self.lm_head(hidden)]
        for block in self.extra:
            outputs.append(self.lm_head(block(hidden)))
        return outputs

    @property
    def num_parameters(self) -> int:
        """Number of unique trainable parameters (tied weights counted once)."""

        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def primary_head(self) -> int:
        """Index of the head used for next-token evaluation (offset +1)."""

        return 0

    def __repr__(self) -> str:  # pragma: no cover - cosmetic only
        return f"{self.__class__.__name__}(k={self.k}, backbone={self.config.model_type})"
