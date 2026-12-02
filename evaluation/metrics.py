"""Evaluation metrics for next-token and multi-token prediction models.

The definitions reproduce the notebook exactly:

* loss is the token-weighted mean cross-entropy over all non-ignored target
  positions (sum of batch losses divided by the total token count);
* perplexity is ``exp(loss)``;
* top-1 accuracy is the fraction of target positions where the arg-max
  prediction is correct;
* MTP models are evaluated with the primary head only (offset ``+1``), which
  makes the comparison with the NTP baseline like-for-like.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from models.objectives import IGNORE_INDEX


@dataclass
class MetricAccumulator:
    """Accumulate sum loss, correct predictions, and token count."""

    total_loss: float = 0.0
    total_correct: int = 0
    total_tokens: int = 0

    def update(self, logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = IGNORE_INDEX) -> None:
        """Add one batch of logits ``[B, T, V]`` and targets ``[B, T]``."""

        if logits.dim() != 3:
            raise ValueError(f"logits must be 3-D, got shape {tuple(logits.shape)}")
        if targets.shape != logits.shape[:2]:
            raise ValueError(
                f"targets shape {tuple(targets.shape)} does not match logits shape {tuple(logits.shape)}"
            )

        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_targets = targets.reshape(-1)
        valid = flat_targets != ignore_index
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            return

        loss_sum = F.cross_entropy(
            flat_logits[valid],
            flat_targets[valid],
            reduction="sum",
        )
        self.total_loss += float(loss_sum.item())
        self.total_correct += int((flat_logits[valid].argmax(dim=-1) == flat_targets[valid]).sum().item())
        self.total_tokens += n_valid

    def compute(self) -> dict[str, float]:
        """Return ``loss``, ``perplexity``, and ``top1_acc``."""

        if self.total_tokens == 0:
            raise ValueError("no valid target tokens were accumulated")
        average_loss = self.total_loss / self.total_tokens
        return {
            "loss": average_loss,
            "perplexity": math.exp(average_loss),
            "top1_acc": self.total_correct / self.total_tokens,
        }


def shift_for_next_token(logits: torch.Tensor, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop the final logit position and shift inputs to next-token targets."""

    if logits.dim() != 3:
        raise ValueError(f"logits must be 3-D, got shape {tuple(logits.shape)}")
    if input_ids.shape != logits.shape[:2]:
        raise ValueError(
            f"input_ids shape {tuple(input_ids.shape)} does not match logits shape {tuple(logits.shape)}"
        )
    return logits[:, :-1, :], input_ids[:, 1:]


@torch.no_grad()
def evaluate_ntp(
    model: torch.nn.Module,
    blocks: torch.Tensor,
    *,
    batch_size: int = 8,
    device: torch.device | str = "cpu",
    max_batches: int | None = None,
    ignore_index: int = IGNORE_INDEX,
) -> dict[str, float]:
    """Evaluate a model that returns an object with a ``logits`` attribute."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    model.eval()
    accumulator = MetricAccumulator()
    for batch_index, start in enumerate(range(0, len(blocks), batch_size)):
        if max_batches is not None and batch_index >= max_batches:
            break
        x = blocks[start : start + batch_size].to(device)
        output = model(x)
        logits = output.logits if hasattr(output, "logits") else output
        prediction_logits, targets = shift_for_next_token(logits, x)
        accumulator.update(prediction_logits, targets, ignore_index=ignore_index)
    return accumulator.compute()


@torch.no_grad()
def evaluate_mtp(
    model: torch.nn.Module,
    blocks: torch.Tensor,
    *,
    batch_size: int = 8,
    device: torch.device | str = "cpu",
    max_batches: int | None = None,
    ignore_index: int = IGNORE_INDEX,
    head_index: int = 0,
) -> dict[str, float]:
    """Evaluate a multi-head model using only its primary (offset ``+1``) head."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    model.eval()
    accumulator = MetricAccumulator()
    for batch_index, start in enumerate(range(0, len(blocks), batch_size)):
        if max_batches is not None and batch_index >= max_batches:
            break
        x = blocks[start : start + batch_size].to(device)
        outputs = model(x)
        if not isinstance(outputs, (list, tuple)) or not outputs:
            raise TypeError("MTP model must return a non-empty list or tuple of logits tensors")
        logits = outputs[head_index]
        prediction_logits, targets = shift_for_next_token(logits, x)
        accumulator.update(prediction_logits, targets, ignore_index=ignore_index)
    return accumulator.compute()


def evaluate_per_head_losses(
    outputs: list[torch.Tensor] | tuple[torch.Tensor, ...],
    input_ids: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> list[float]:
    """Return each head's mean cross-entropy for logging and diagnostics."""

    from models.objectives import per_head_cross_entropy

    losses = per_head_cross_entropy(outputs, input_ids, ignore_index=ignore_index)
    return [float(loss.item()) for loss in losses]
