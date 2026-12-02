"""Target construction and loss functions for next-token and multi-token training.

The definitions here are intentionally identical to the final notebook
implementation (cell 5's helper functions, used by the cell-6 model):

* head ``i`` (1-based) predicts the token ``i`` positions to the right;
* the final ``i`` positions of that head's target are set to ``-100``;
* ``-100`` is also propagated from padded input positions;
* ``F.cross_entropy(..., ignore_index=-100)`` skips invalid positions;
* the MTP objective is a weighted sum of per-head mean cross-entropies.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100


def build_mtp_targets(
    labels: torch.Tensor,
    k: int,
    ignore_index: int = IGNORE_INDEX,
) -> list[torch.Tensor]:
    """Build ``k`` shifted future-token target tensors.

    For a label sequence ``[x1, x2, ..., xT]``:

    * target 1 is ``[x2, x3, ..., xT, ignore]``;
    * target 2 is ``[x3, x4, ..., ignore, ignore]``;
    * and so on.

    Parameters
    ----------
    labels:
        Integer tensor of shape ``[batch, sequence]``.
    k:
        Number of future offsets (must be at least 1).
    ignore_index:
        Value assigned to positions that have no valid future token.

    Returns
    -------
    list[torch.Tensor]
        ``k`` tensors with the same shape and dtype as ``labels``.
    """

    if labels.dim() != 2:
        raise ValueError(f"labels must be 2-D [batch, sequence], got shape {tuple(labels.shape)}")
    if k < 1:
        raise ValueError("k must be at least 1")

    _, sequence_length = labels.shape
    targets: list[torch.Tensor] = []
    for offset in range(1, k + 1):
        target = torch.full_like(labels, ignore_index)
        if offset < sequence_length:
            target[:, : sequence_length - offset] = labels[:, offset:]
        targets.append(target)
    return targets


def causal_lm_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Standard next-token cross-entropy after dropping the final position."""

    if logits.dim() != 3:
        raise ValueError(f"logits must be 3-D [batch, sequence, vocab], got {tuple(logits.shape)}")
    if input_ids.shape != logits.shape[:2]:
        raise ValueError(
            f"input_ids shape {tuple(input_ids.shape)} does not match logits shape {tuple(logits.shape)}"
        )

    shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
    shift_labels = input_ids[:, 1:].reshape(-1)
    return F.cross_entropy(shift_logits, shift_labels, ignore_index=ignore_index)


def per_head_cross_entropy(
    logits: Sequence[torch.Tensor],
    input_ids: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> list[torch.Tensor]:
    """Return the mean cross-entropy for every MTP head.

    Each head is averaged over its own valid positions.  A head with no valid
    positions raises a clear error instead of silently returning ``NaN``.
    """

    if len(logits) == 0:
        raise ValueError("at least one head is required")

    targets = build_mtp_targets(input_ids, k=len(logits), ignore_index=ignore_index)
    losses: list[torch.Tensor] = []
    for index, (head_logits, target) in enumerate(zip(logits, targets), start=1):
        if head_logits.shape[:2] != input_ids.shape:
            raise ValueError(
                f"head {index} logits shape {tuple(head_logits.shape)} does not match "
                f"input shape {tuple(input_ids.shape)}"
            )
        valid = int((target != ignore_index).sum().item())
        if valid == 0:
            raise ValueError(
                f"head {index} has no valid target positions; sequence length must exceed the offset"
            )
        loss = F.cross_entropy(
            head_logits.reshape(-1, head_logits.size(-1)),
            target.reshape(-1),
            ignore_index=ignore_index,
        )
        losses.append(loss)
    return losses


def mtp_loss(
    logits: Sequence[torch.Tensor],
    input_ids: torch.Tensor,
    weights: Sequence[float],
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Weighted multi-head cross-entropy: ``sum_i w_i * CE_i``.

    The weights are applied to per-head mean losses, matching the notebook's
    ``[1.0, 0.5]`` objective.  They are not required to sum to one.
    """

    if len(logits) != len(weights):
        raise ValueError(f"got {len(logits)} heads but {len(weights)} weights")
    if len(weights) == 0:
        raise ValueError("at least one loss weight is required")

    losses = per_head_cross_entropy(logits, input_ids, ignore_index=ignore_index)
    total = torch.zeros((), device=losses[0].device, dtype=torch.float32)
    for weight, loss in zip(weights, losses):
        total = total + float(weight) * loss.float()
    return total
