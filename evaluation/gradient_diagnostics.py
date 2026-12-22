"""Exploratory gradient-conflict diagnostics for a trained MTP checkpoint.

This reproduces the notebook's cell 24/25 diagnostic: for each validation
batch, compute the gradient of the offset-``+1`` loss and the offset-``+2``
loss with respect to every Transformer block, flatten each gradient, and take
their cosine similarity.  A negative cosine similarity is reported as a
conflict.

The diagnostic is *not* a training objective and was not used to select a
model.  It is reported as exploratory evidence only.

Example::

    python -m evaluation.gradient_diagnostics \
        --checkpoint "C:/path/to/standard_mtp.pt" \
        --batches 5 --batch-size 2 \
        --output results/gradient_conflict.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.wikitext import load_wikitext_blocks
from evaluation.evaluate_checkpoints import load_checkpoint_model
from models.objectives import build_mtp_targets
from training.common import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-name", default="gpt2")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    blocks, _tokenizer = load_wikitext_blocks(splits=(args.split,))
    dataset = blocks[args.split]
    model = load_checkpoint_model("mtp", args.checkpoint, model_name=args.model_name, k=args.k, device=device)
    model.eval()

    n_layers = len(model.backbone.h)
    similarities: list[list[float]] = [[] for _ in range(n_layers)]

    for batch_index in range(args.batches):
        start = batch_index * args.batch_size
        x = dataset[start : start + args.batch_size].to(device)
        if len(x) == 0:
            break

        outputs = model(x)
        targets = build_mtp_targets(x, model.k)
        head_losses = [
            F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                target.reshape(-1),
                ignore_index=-100,
            )
            for logits, target in zip(outputs, targets)
        ]

        for layer_index, layer in enumerate(model.backbone.h):
            parameters = [parameter for parameter in layer.parameters() if parameter.requires_grad]
            grads_primary = torch.autograd.grad(
                head_losses[0], parameters, retain_graph=True, allow_unused=True
            )
            grads_auxiliary = torch.autograd.grad(
                head_losses[1], parameters, retain_graph=True, allow_unused=True
            )
            g_primary = torch.cat(
                [gradient.detach().float().reshape(-1) for gradient in grads_primary if gradient is not None]
            )
            g_auxiliary = torch.cat(
                [gradient.detach().float().reshape(-1) for gradient in grads_auxiliary if gradient is not None]
            )
            if g_primary.numel() == 0 or g_auxiliary.numel() == 0:
                raise RuntimeError(f"layer {layer_index} produced no gradients")
            similarities[layer_index].append(
                float(F.cosine_similarity(g_primary.unsqueeze(0), g_auxiliary.unsqueeze(0)).item())
            )

    results = []
    for layer_index, values in enumerate(similarities):
        results.append(
            {
                "layer": layer_index,
                "mean_cosine": float(sum(values) / len(values)) if values else None,
                "conflict_batches": int(sum(value < 0 for value in values)),
                "conflict_rate_percent": 100.0 * sum(value < 0 for value in values) / len(values)
                if values
                else None,
                "batches": len(values),
            }
        )

    payload = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "split": args.split,
        "batch_size": args.batch_size,
        "num_batches": args.batches,
        "layers": results,
        "note": "Exploratory diagnostic; negative cosine similarity is labelled a conflict.",
    }
    print(payload)
    if args.output:
        save_json(args.output, payload)


if __name__ == "__main__":
    main()
