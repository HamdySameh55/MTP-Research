"""GPT-2 next-token prediction (NTP) baseline.

The original notebook used ``AutoModelForCausalLM.from_pretrained("gpt2")``
directly.  This wrapper keeps the same parameter names as the saved baseline
checkpoint (``transformer.*`` and ``lm_head.*``) so the original
``base_ntp.pt`` state dictionary can be loaded without key remapping.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel


@dataclass
class CausalLMOutput:
    """Minimal output container compatible with ``output.logits`` usage."""

    logits: torch.Tensor
    loss: torch.Tensor | None = None


class BaseNTP(nn.Module):
    """A GPT-2 causal language model for next-token prediction.

    Parameters
    ----------
    gpt2:
        A Hugging Face ``GPT2LMHeadModel``.  Its transformer body and language
        modelling head are reused directly; the embedding matrix and the head
        remain tied, as in GPT-2.
    """

    def __init__(self, gpt2: GPT2LMHeadModel) -> None:
        super().__init__()
        self.transformer = gpt2.transformer
        self.lm_head = gpt2.lm_head
        self.config = gpt2.config
        self.tie_weights()

    @classmethod
    def from_pretrained(cls, model_name: str = "gpt2", **kwargs) -> "BaseNTP":
        """Load a pretrained GPT-2 model and wrap it."""

        return cls(GPT2LMHeadModel.from_pretrained(model_name, **kwargs))

    def tie_weights(self) -> None:
        """Tie the output projection to the token embedding matrix."""

        self.lm_head.weight = self.transformer.wte.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs,
    ) -> CausalLMOutput:
        """Return next-token logits and, optionally, the shifted CE loss.

        ``labels`` is expected to have the same shape as ``input_ids``.  When
        supplied, the standard causal shift is applied internally:
        position ``t`` predicts ``labels[t + 1]``.
        """

        hidden = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        ).last_hidden_state
        logits = self.lm_head(hidden)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return CausalLMOutput(logits=logits, loss=loss)

    @property
    def num_parameters(self) -> int:
        """Number of unique trainable parameters (tied weights counted once)."""

        return sum(p.numel() for p in self.parameters() if p.requires_grad)
