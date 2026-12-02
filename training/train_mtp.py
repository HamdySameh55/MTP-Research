"""Training entry point for the Standard MTP model.

This recreates the notebook's final MTP experiment (cell 6 onward):

* a shared GPT-2 backbone with the original language-model head for offset
  ``+1`` and a zero-initialised residual head for offset ``+2``;
* weighted per-head cross-entropy with weights ``[1.0, 0.5]``;
* the same data order, optimizer, batch size, and one-epoch budget as the
  baseline;
* evaluation on the primary head only, for a like-for-like comparison.

Run from the repository root::

    python -m training.train_mtp --config configs/standard_mtp.yaml

Use ``--max-steps`` only for smoke tests; it is not the archived experiment.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.wikitext import load_wikitext_blocks
from evaluation.metrics import evaluate_mtp
from models.mtp_model import GPT2MTP
from models.objectives import mtp_loss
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
    parser.add_argument("--config", default="configs/standard_mtp.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-steps", type=int, default=None, help="smoke-test step limit")
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument("--no-save", action="store_true", help="do not write checkpoint/results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    model_cfg = config["model"]
    training_cfg = config["training"]
    data_cfg = config["data"]
    seed = int(config.get("seed", 42))
    seed_everything(seed)

    device = torch.device(args.device)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"environment: {environment_info()}")

    k = int(model_cfg.get("k", 2))
    weights = [float(weight) for weight in model_cfg.get("loss_weights", [1.0, 0.5])]
    if len(weights) != k:
        raise ValueError(f"expected {k} loss weights, got {weights}")

    blocks, _tokenizer = load_wikitext_blocks(
        dataset_name=data_cfg["dataset"],
        config_name=data_cfg["config"],
        tokenizer_name=data_cfg["tokenizer"],
        block_size=int(data_cfg["block_size"]),
        splits=tuple(data_cfg["splits"]),
    )
    print({name: tuple(tensor.shape) for name, tensor in blocks.items()})

    model = GPT2MTP.from_pretrained(model_cfg["name"], k=k).to(device)
    print(f"trainable parameters: {count_parameters(model):,}")
    print(f"heads: {k}; loss weights: {weights}")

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
        return mtp_loss(current_model(batch), batch, weights)

    checkpoint_path = Path(config["output"]["checkpoint"])
    log_path = checkpoint_path.parent / "mtp_training_log.jsonl"
    result: dict[str, object] = {
        "experiment": config["experiment"],
        "seed": seed,
        "device": str(device),
        "parameters": count_parameters(model),
        "heads": k,
        "loss_weights": weights,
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

    validation = evaluate_mtp(
        model,
        blocks["validation"],
        batch_size=int(config["evaluation"]["batch_size"]),
        device=device,
        max_batches=args.max_eval_batches,
    )
    test = evaluate_mtp(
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
        save_json(checkpoint_path.parent / "mtp_run_metadata.json", result)
        print(f"saved checkpoint: {checkpoint_path}")
        print(f"saved results: {config['output']['results']}, {config['output']['test_results']}")


if __name__ == "__main__":
    main()
