"""Training entry point for the Base NTP model (GPT-2 fine-tuning).

This recreates the notebook's training loop for the baseline:

1. load WikiText-2 Raw, tokenise with GPT-2, and build 256-token blocks;
2. start from pretrained ``gpt2``;
3. shuffle block indices with a seeded CPU generator;
4. for one epoch, use AdamW with batch size 8 and FP16 autocast on CUDA;
5. evaluate on validation and test sets with the token-weighted metrics;
6. save the checkpoint and JSON result files.

Run from the repository root::

    python -m training.train_base --config configs/base_ntp.yaml

Use ``--max-steps`` only for smoke tests; it is not the archived experiment.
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
from evaluation.metrics import evaluate_ntp
from models.base_ntp import BaseNTP
from training.common import (
    append_jsonl,
    build_optimizer,
    count_parameters,
    environment_info,
    load_config,
    make_grad_scaler,
    peak_memory_gb,
    reset_peak_memory_stats,
    save_json,
    seed_everything,
    train_one_epoch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base_ntp.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-steps", type=int, default=None, help="smoke-test step limit")
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument("--no-save", action="store_true", help="do not write checkpoint/results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    training_cfg = config["training"]
    data_cfg = config["data"]
    seed = int(config.get("seed", 42))
    seed_everything(seed)

    device = torch.device(args.device)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"environment: {environment_info()}")

    blocks, _tokenizer = load_wikitext_blocks(
        dataset_name=data_cfg["dataset"],
        config_name=data_cfg["config"],
        tokenizer_name=data_cfg["tokenizer"],
        block_size=int(data_cfg["block_size"]),
        splits=tuple(data_cfg["splits"]),
    )
    print({name: tuple(tensor.shape) for name, tensor in blocks.items()})

    model = BaseNTP.from_pretrained(config["model"]["name"]).to(device)
    print(f"trainable parameters: {count_parameters(model):,}")

    optimizer = build_optimizer(
        model,
        learning_rate=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg["weight_decay"]),
        betas=training_cfg["betas"],
        eps=float(training_cfg["eps"]),
    )
    scaler = make_grad_scaler(device)
    reset_peak_memory_stats(device)

    def loss_fn(current_model: torch.nn.Module, batch: torch.Tensor) -> torch.Tensor:
        logits = current_model(batch).logits
        return F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.size(-1)),
            batch[:, 1:].reshape(-1),
        )

    checkpoint_path = Path(config["output"]["checkpoint"])
    log_path = checkpoint_path.parent / "base_training_log.jsonl"
    result: dict[str, object] = {
        "experiment": config["experiment"],
        "seed": seed,
        "device": str(device),
        "parameters": count_parameters(model),
        "train_blocks": int(len(blocks["train"])),
        "validation_blocks": int(len(blocks["validation"])),
        "test_blocks": int(len(blocks["test"])),
        "batch_size": int(training_cfg["batch_size"]),
        "learning_rate": float(training_cfg["learning_rate"]),
    }

    epoch_summary = train_one_epoch(
        model,
        blocks["train"],
        batch_size=int(training_cfg["batch_size"]),
        optimizer=optimizer,
        scaler=scaler,
        device=device,
        loss_fn=loss_fn,
        seed=seed,
        log_every=int(training_cfg["log_every"]),
        max_steps=args.max_steps,
    )
    for record in epoch_summary.pop("records"):
        append_jsonl(log_path, record)

    validation = evaluate_ntp(
        model,
        blocks["validation"],
        batch_size=int(config["evaluation"]["batch_size"]),
        device=device,
        max_batches=args.max_eval_batches,
    )
    test = evaluate_ntp(
        model,
        blocks["test"],
        batch_size=int(config["evaluation"]["batch_size"]),
        device=device,
        max_batches=args.max_eval_batches,
    )
    peak_memory = peak_memory_gb(device)

    validation["train_time_s"] = round(float(epoch_summary["elapsed_seconds"]), 1)
    if peak_memory is not None:
        validation["peak_mem_GB"] = round(peak_memory, 2)

    result.update(
        {
            "steps_run": epoch_summary["steps_run"],
            "total_steps_in_epoch": epoch_summary["total_steps_in_epoch"],
            "training": epoch_summary,
            "validation": validation,
            "test": test,
        }
    )
    print(result)

    if not args.no_save:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint_path)
        save_json(config["output"]["results"], validation)
        save_json(config["output"]["test_results"], test)
        save_json(checkpoint_path.parent / "base_run_metadata.json", result)
        print(f"saved checkpoint: {checkpoint_path}")
        print(f"saved results: {config['output']['results']}, {config['output']['test_results']}")


if __name__ == "__main__":
    main()
