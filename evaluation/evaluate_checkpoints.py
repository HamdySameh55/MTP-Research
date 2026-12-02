"""Evaluate a saved Base NTP or Standard MTP checkpoint.

The checkpoint format is the one produced by ``training/train_base.py`` and
``training/train_mtp.py`` (plain ``state_dict`` files).

Examples
--------
Evaluate the archived baseline on the test split::

    python -m evaluation.evaluate_checkpoints \
        --kind base \
        --checkpoint "C:/path/to/base_ntp.pt" \
        --split test

Evaluate the archived MTP checkpoint on validation::

    python -m evaluation.evaluate_checkpoints \
        --kind mtp --k 2 \
        --checkpoint "C:/path/to/standard_mtp.pt" \
        --split validation
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.wikitext import load_wikitext_blocks
from evaluation.metrics import evaluate_mtp, evaluate_ntp
from models.base_ntp import BaseNTP
from models.mtp_model import GPT2MTP
from models.objectives import IGNORE_INDEX
from training.common import environment_info, save_json


def load_checkpoint_model(
    kind: str,
    checkpoint: str | Path,
    *,
    model_name: str = "gpt2",
    k: int = 2,
    device: torch.device | str = "cpu",
) -> torch.nn.Module:
    """Build the architecture from the GPT-2 config and load a state dict."""

    if kind not in {"base", "mtp"}:
        raise ValueError("kind must be 'base' or 'mtp'")

    config = GPT2Config.from_pretrained(model_name)
    pretrained = GPT2LMHeadModel(config)
    model: torch.nn.Module = BaseNTP(pretrained) if kind == "base" else GPT2MTP(pretrained, k=k)

    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict):
        raise TypeError(f"checkpoint must contain a state dict, got {type(state_dict).__name__}")
    model.load_state_dict(state_dict, strict=True)
    return model.to(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=["base", "mtp"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-name", default="gpt2")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"device: {device}")
    print(f"environment: {environment_info()}")

    blocks, _tokenizer = load_wikitext_blocks(splits=(args.split,))
    model = load_checkpoint_model(
        args.kind,
        args.checkpoint,
        model_name=args.model_name,
        k=args.k,
        device=device,
    )
    evaluator = evaluate_ntp if args.kind == "base" else evaluate_mtp
    metrics = evaluator(
        model,
        blocks[args.split],
        batch_size=args.batch_size,
        device=device,
        max_batches=args.max_batches,
        ignore_index=IGNORE_INDEX,
    )
    print(metrics)
    if args.output:
        save_json(args.output, metrics)


if __name__ == "__main__":
    main()
