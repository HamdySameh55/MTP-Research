"""Shared training utilities: configuration, seeding, device handling, logging."""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a YAML configuration file and require a mapping at the top level."""

    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"configuration at {path} must be a mapping")
    return config


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU and all CUDA devices).

    The original notebook seeded ``random``, ``torch``, and CUDA.  NumPy is
    added here because plotting and analysis use it; it does not affect the
    model's training stream.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve ``auto``/``cpu``/``cuda`` (or a device string) to a device."""

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def autocast_context(device: torch.device):
    """Return the notebook's FP16 autocast context on CUDA, else a no-op."""

    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def make_grad_scaler(device: torch.device) -> torch.amp.GradScaler:
    """Create a CUDA gradient scaler; disabled on CPU for portable smoke tests."""

    return torch.amp.GradScaler("cuda", enabled=device.type == "cuda")


def reset_peak_memory_stats(device: torch.device) -> None:
    """Reset CUDA peak-memory accounting when running on a GPU."""

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak_memory_gb(device: torch.device) -> float | None:
    """Return ``max_memory_allocated`` in GB using the notebook's 1e9 divisor."""

    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated() / 1e9


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """Count unique parameters, optionally restricting to trainable ones."""

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )


def build_optimizer(
    model: torch.nn.Module,
    learning_rate: float,
    weight_decay: float = 0.01,
    betas: Sequence[float] = (0.9, 0.999),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Build AdamW with the explicit defaults used by the notebook.

    The notebook only passed the learning rate, so PyTorch's AdamW defaults
    (``weight_decay=0.01``, ``betas=(0.9, 0.999)``, ``eps=1e-8``) applied.
    They are made explicit here for reproducibility.
    """

    return torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=tuple(betas),
        eps=eps,
        weight_decay=weight_decay,
    )


def make_shuffled_order(n_blocks: int, seed: int) -> torch.Tensor:
    """Recreate the notebook's seeded CPU ``randperm`` over training blocks."""

    return torch.randperm(n_blocks, generator=torch.Generator().manual_seed(seed))


def save_json(path: str | os.PathLike[str], payload: Any) -> None:
    """Write indented UTF-8 JSON, creating parent directories."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def append_jsonl(path: str | os.PathLike[str], record: dict[str, Any]) -> None:
    """Append one JSON object to a JSONL file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def environment_info() -> dict[str, str]:
    """Collect the versions that matter for reproducing a run."""

    import importlib.metadata as metadata

    packages = ["torch", "transformers", "datasets", "numpy", "pandas", "PyYAML"]
    info = {"python": os.sys.version.split()[0]}
    for package in packages:
        try:
            info[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            info[package] = "not installed"
    info["cuda_available"] = str(torch.cuda.is_available())
    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda or "unknown"
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def train_one_epoch(
    model: torch.nn.Module,
    blocks: torch.Tensor,
    batch_size: int,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    loss_fn: Callable[[torch.nn.Module, torch.Tensor], torch.Tensor],
    *,
    seed: int,
    log_every: int = 100,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run one pass over the training blocks with the notebook's update order.

    The loss function receives ``(model, batch)`` so the same loop can train
    the base NTP model and the multi-head MTP model.
    """

    if len(blocks) == 0:
        raise ValueError("cannot train on an empty block tensor")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    model.train()
    order = make_shuffled_order(len(blocks), seed)
    total_steps = math.ceil(len(blocks) / batch_size)
    steps_to_run = total_steps if max_steps is None else min(total_steps, max_steps)

    records: list[dict[str, float | int]] = []
    start = time.perf_counter()

    for step, start_index in enumerate(range(0, len(order), batch_size)):
        if step >= steps_to_run:
            break

        batch = blocks[order[start_index : start_index + batch_size]].to(device)
        with autocast_context(device):
            loss = loss_fn(model, batch)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loss_value = float(loss.detach().item())
        records.append({"step": step, "loss": loss_value, "num_blocks": int(batch.size(0))})
        if step % log_every == 0:
            print(f"step {step:4d}  train loss {loss_value:.4f}")

    elapsed = time.perf_counter() - start
    return {
        "steps_run": len(records),
        "total_steps_in_epoch": total_steps,
        "elapsed_seconds": elapsed,
        "records": records,
        "final_step_loss": records[-1]["loss"] if records else None,
    }
