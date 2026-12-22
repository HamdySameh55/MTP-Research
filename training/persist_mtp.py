"""Training entry point for PERSIST-MTP (Phase 2 proposal).

PERSIST-MTP is a persistence-aware, selective gradient-projection extension to
standard MTP. Per training step it:

1. runs one forward pass over the shared backbone;
2. computes separate primary (+1) and auxiliary (+2) losses via two backward
   passes, capturing per-layer gradients for the shared Transformer blocks;
3. updates the rolling-window cosine monitor for each selected layer;
4. projects the auxiliary gradient onto the normal plane of the primary
   gradient only in layers that are persistently conflicted *and* currently show
   a negative dot product;
5. combines ``g_primary + lambda * g_auxiliary`` per layer and steps the
   optimizer;

The primary gradient is never projected or down-weighted. Early layers and
non-conflicted layers keep the ordinary combined gradient.

Modes (set via ``config["persist"]["mode"]``):

* ``persist``   — PERSIST-MTP: persistence-gated selective projection (primary).
* ``immediate`` — Naive PCGrad control: project whenever dot < 0 (condition C).
* ``monitor_only`` — Detection/logging only, no projection (condition F).

Run from the repository root::

    python -m training.persist_mtp --config configs/persist_mtp.yaml

Use ``--max-steps`` only for smoke tests; it is not the archived experiment.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.wikitext import load_wikitext_blocks
from evaluation.metrics import evaluate_mtp, evaluate_per_head_losses
from models.mtp_model import GPT2MTP
from models.objectives import build_mtp_targets, per_head_cross_entropy
from models.projection import PersistentProjection, combine_gradients, project_auxiliary_gradient
from models.gradient_monitor import GradientConflictMonitor
from training.common import (
    build_optimizer,
    count_parameters,
    environment_info,
    load_config,
    make_grad_scaler,
    peak_memory_gb,
    reset_peak_memory_stats,
    save_json,
    seed_everything,
)


def _block_params(model: GPT2MTP, block_index: int) -> list:
    """Return the parameter tensors belonging to Transformer block ``block_index``."""

    return list(model.backbone.h[block_index].parameters())


def _collect_layer_gradients(
    model: GPT2MTP, selected_layers: list[int]
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Flatten and pair primary/auxiliary gradients per selected block.

    ``.grad`` currently holds the auxiliary gradient; the primary gradient was
    captured earlier on each parameter as ``_mtp_primary_grad``.
    """

    layer_gradients: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for block_index in selected_layers:
        g_primary_parts = []
        g_auxiliary_parts = []
        for p in _block_params(model, block_index):
            if p.grad is None:
                continue
            g_auxiliary_parts.append(p.grad.detach().reshape(-1))
            primary_grad = getattr(p, "_mtp_primary_grad", None)
            if primary_grad is not None:
                g_primary_parts.append(primary_grad.detach().reshape(-1))
        if g_primary_parts and g_auxiliary_parts:
            layer_gradients[block_index] = (
                torch.cat(g_primary_parts),
                torch.cat(g_auxiliary_parts),
            )
    return layer_gradients


def _capture_primary_gradients(model: GPT2MTP, selected_layers: list[int]) -> None:
    """Store the current ``.grad`` (primary) on each selected-block parameter."""

    for block_index in selected_layers:
        for p in _block_params(model, block_index):
            if p.grad is not None:
                p._mtp_primary_grad = p.grad.detach().clone()


def _clear_primary_grad_capture(model: GPT2MTP, selected_layers: list[int]) -> None:
    """Remove the temporary primary-gradient attribute after use."""

    for block_index in selected_layers:
        for p in _block_params(model, block_index):
            if hasattr(p, "_mtp_primary_grad"):
                delattr(p, "_mtp_primary_grad")


def _apply_combined_gradients(
    model: GPT2MTP,
    selected_layers: list[int],
    layer_combined: dict[int, torch.Tensor],
) -> None:
    """Write combined gradients back into selected-block parameters."""

    for block_index in selected_layers:
        if block_index not in layer_combined:
            continue
        combined = layer_combined[block_index]
        offset = 0
        for p in _block_params(model, block_index):
            if p.grad is None:
                continue
            n = p.numel()
            p.grad = combined[offset : offset + n].view_as(p).clone()
            offset += n


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/persist_mtp.yaml")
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
    persist_cfg = config.get("persist", {})
    seed = int(config.get("seed", 42))
    seed_everything(seed)

    device = torch.device(args.device)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"environment: {environment_info()}")

    k = int(model_cfg.get("k", 2))
    weights = [float(w) for w in model_cfg.get("loss_weights", [1.0, 0.5])]
    if len(weights) != k:
        raise ValueError(f"expected {k} loss weights, got {weights}")
    aux_weight_mode = str(model_cfg.get("aux_weight_mode", "fixed"))
    if aux_weight_mode not in ("fixed", "balanced"):
        raise ValueError(f"Unknown model.aux_weight_mode: {aux_weight_mode}")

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

    # --- PERSIST-MTP configuration ---
    n_layers = len(model.backbone.h)
    default_selected = list(range(max(0, n_layers - 4), n_layers))  # final 4 blocks
    selected_layers = [int(i) for i in persist_cfg.get("selected_layers", default_selected)]
    window = int(persist_cfg.get("window", 50))
    threshold = float(persist_cfg.get("threshold", 0.0))
    consecutive = int(persist_cfg.get("consecutive", 3))
    check_every = int(persist_cfg.get("check_every", 1))
    mode = str(persist_cfg.get("mode", "persist"))  # "persist" | "immediate" | "monitor_only" | "none" | "signmask"
    print(
        f"PERSIST-MTP: mode={mode}, aux_weight_mode={aux_weight_mode}, "
        f"selected_layers={selected_layers}, window={window}, "
        f"threshold={threshold}, consecutive={consecutive}, check_every={check_every}"
    )

    monitor = GradientConflictMonitor(
        selected_layers,
        window=window,
        threshold=threshold,
        consecutive=consecutive,
    )
    projector = PersistentProjection(
        selected_layers,
        monitor,
        auxiliary_weight=weights[1] if len(weights) > 1 else 0.5,
    )

    optimizer = build_optimizer(
        model,
        learning_rate=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg["weight_decay"]),
        betas=training_cfg["betas"],
        eps=float(training_cfg["eps"]),
    )
    reset_peak_memory_stats(device)

    def _global_grad_sq() -> float:
        s = 0.0
        for p in model.parameters():
            if p.grad is not None:
                s += float(p.grad.detach().pow(2).sum())
        return s

    batch_size = int(training_cfg["batch_size"])
    log_every = int(training_cfg["log_every"])
    steps_to_run = (
        len(blocks["train"]) // batch_size
        if args.max_steps is None
        else min(len(blocks["train"]) // batch_size, args.max_steps)
    )

    order = torch.randperm(len(blocks["train"]), generator=torch.Generator().manual_seed(seed))

    model.train()
    step_records: list[dict] = []
    conflict_log: list[dict] = []
    aux_weight_history: list[float] = []
    start = time.perf_counter()

    for step, start_index in enumerate(range(0, len(order), batch_size)):
        if step >= steps_to_run:
            break
        batch = blocks["train"][order[start_index : start_index + batch_size]].to(device)

        optimizer.zero_grad(set_to_none=True)

        # --- Forward pass ---
        outputs = model(batch)  # [logits_head1, logits_head2]

        # Correct per-head losses.  Computing them from the full output list
        # keeps the target offsets aligned with the heads: head 0 -> +1,
        # head 1 -> +2.  (Using per_head_cross_entropy([outputs[1]], ...) would
        # build a k=1 target list and train the auxiliary head on the +1 token.)
        head_losses = per_head_cross_entropy(outputs, batch)
        if len(head_losses) != len(weights):
            raise ValueError(f"heads/weights mismatch: {len(head_losses)} vs {len(weights)}")
        loss_primary = head_losses[0]
        loss_auxiliary = head_losses[1]

        # --- Primary loss backward: capture g_primary ---
        loss_primary.backward(retain_graph=True)
        _capture_primary_gradients(model, selected_layers)
        primary_grad_sq = _global_grad_sq() if aux_weight_mode == "balanced" else None
        model.zero_grad(set_to_none=True)

        # --- Auxiliary loss backward: capture g_auxiliary ---
        loss_auxiliary.backward(retain_graph=True)
        layer_gradients = _collect_layer_gradients(model, selected_layers)
        aux_grad_sq = _global_grad_sq() if aux_weight_mode == "balanced" else None
        model.zero_grad(set_to_none=True)

        # Norm-balanced auxiliary weight (conditions G/H):
        # lambda_t = clip(||g_p||_2 / (||g_a||_2 + eps), 0.05, 2.0)
        if aux_weight_mode == "balanced":
            assert primary_grad_sq is not None and aux_grad_sq is not None
            lambda_aux = max(
                0.05, min(2.0, math.sqrt(primary_grad_sq) / (math.sqrt(aux_grad_sq) + 1e-12))
            )
            aux_weight_history.append(lambda_aux)
        else:
            lambda_aux = float(weights[1]) if len(weights) > 1 else 0.5

        step_weights = [float(weights[0]), lambda_aux] + [float(w) for w in weights[2:]]
        total_loss = torch.zeros((), device=batch.device, dtype=torch.float32)
        for weight, head_loss in zip(step_weights, head_losses):
            total_loss = total_loss + float(weight) * head_loss.float()

        # --- Monitor + selective projection on selected layers ---
        do_check = (step % check_every) == 0
        conflicted_flags: dict[int, bool] = {}
        layer_combined: dict[int, torch.Tensor] = {}

        if do_check and layer_gradients:
            if mode in ("monitor_only", "none"):
                # Detection/logging only: ordinary combined gradient everywhere.
                conflicted_flags = monitor.update(layer_gradients)
                for layer in selected_layers:
                    if layer in layer_gradients:
                        g_p, g_a = layer_gradients[layer]
                        layer_combined[layer] = combine_gradients(
                            g_p, g_a, auxiliary_weight=lambda_aux, project=False
                        )

            elif mode == "immediate":
                # Naive PCGrad: project whenever dot < 0, no persistence.
                conflicted_flags = {layer: False for layer in selected_layers}
                for layer in selected_layers:
                    if layer not in layer_gradients:
                        continue
                    g_p, g_a = layer_gradients[layer]
                    project = float(torch.dot(g_a.reshape(-1), g_p.reshape(-1))) < 0
                    if project:
                        projector.projection_events[layer] += 1
                    layer_combined[layer] = combine_gradients(
                        g_p, g_a, auxiliary_weight=lambda_aux, project=project
                    )

            elif mode == "signmask":
                # Adam-aware sign masking (condition I): zero opposing coordinates.
                conflicted_flags = monitor.update(layer_gradients)
                for layer in selected_layers:
                    if layer not in layer_gradients:
                        continue
                    g_p, g_a = layer_gradients[layer]
                    projector.projection_events[layer] += 1
                    layer_combined[layer] = combine_gradients(
                        g_p, g_a, auxiliary_weight=lambda_aux, sign_mask=True
                    )

            else:
                # PERSIST-MTP: persistence-gated selective projection.
                layer_combined = projector(layer_gradients, auxiliary_weight=lambda_aux)
                conflicted_flags = {
                    layer: bool(monitor.states[layer].is_conflicted)
                    for layer in selected_layers
                }

            # Record conflict diagnostics for this check step.
            conflict_record = {"step": step, "check": do_check}
            for layer in selected_layers:
                state = monitor.states[layer]
                conflict_record[f"layer_{layer}_cosine"] = (
                    state.history[-1] if state.history else None
                )
                conflict_record[f"layer_{layer}_window_mean"] = state.window_mean
                conflict_record[f"layer_{layer}_conflicted"] = bool(state.is_conflicted)
            conflict_log.append(conflict_record)

        # --- Full combined backward to populate ALL gradients ---
        total_loss.backward()

        # Overwrite selected-block gradients with the (possibly projected)
        # combined gradient. When no check happened this step, .grad already
        # holds the ordinary combined gradient from total_loss.backward(), so
        # nothing is overwritten and behaviour matches standard MTP.
        if layer_combined:
            _apply_combined_gradients(model, selected_layers, layer_combined)

        optimizer.step()

        loss_value = float(total_loss.detach().item())
        step_records.append(
            {"step": step, "loss": loss_value, "num_blocks": int(batch.size(0))}
        )
        if step % log_every == 0:
            print(f"step {step:4d}  train loss {loss_value:.4f}")

    # Flush conflict log.
    checkpoint_path = Path(config["output"]["checkpoint"])
    conflict_log_path = checkpoint_path.parent / "persist_mtp_conflict_log.jsonl"
    if conflict_log:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with open(conflict_log_path, "w", encoding="utf-8") as handle:
            for record in conflict_log:
                handle.write(json.dumps(record) + "\n")

    elapsed = time.perf_counter() - start
    _clear_primary_grad_capture(model, selected_layers)

    # --- Evaluation ---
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

    # Per-head validation losses (secondary metric).
    per_head_val = None
    model.eval()
    with torch.no_grad():
        val_batch = blocks["validation"][: int(config["evaluation"]["batch_size"])].to(device)
        val_outputs = model(val_batch)
        per_head_val = evaluate_per_head_losses(val_outputs, val_batch)

    peak_memory = peak_memory_gb(device)

    validation["train_time_s"] = round(float(elapsed), 1)
    if peak_memory is not None:
        validation["peak_mem_GB"] = round(peak_memory, 2)
    if per_head_val is not None:
        validation["per_head_val_loss"] = per_head_val

    projection_summary = {
        layer: projector.projection_events.get(layer, 0) for layer in selected_layers
    }

    result: dict[str, object] = {
        "experiment": config["experiment"],
        "seed": seed,
        "device": str(device),
        "parameters": count_parameters(model),
        "heads": k,
        "loss_weights": weights,
        "aux_weight_mode": aux_weight_mode,
        "aux_weight_mean": round(sum(aux_weight_history) / len(aux_weight_history), 4)
        if aux_weight_history
        else weights[1],
        "persist_mode": mode,
        "selected_layers": selected_layers,
        "window": window,
        "threshold": threshold,
        "consecutive": consecutive,
        "check_every": check_every,
        "train_blocks": int(len(blocks["train"])),
        "validation_blocks": int(len(blocks["validation"])),
        "test_blocks": int(len(blocks["test"])),
        "batch_size": batch_size,
        "learning_rate": float(training_cfg["learning_rate"]),
        "steps_run": len(step_records),
        "total_steps_in_epoch": steps_to_run,
        "training": {"steps_run": len(step_records), "elapsed_seconds": elapsed},
        "conflict_log_path": str(conflict_log_path),
        "projection_events": projection_summary,
        "total_projection_events": sum(projection_summary.values()),
        "validation": validation,
        "test": test,
    }
    print(result)

    if not args.no_save:
        torch.save(model.state_dict(), checkpoint_path)
        save_json(config["output"]["results"], validation)
        save_json(config["output"]["test_results"], test)
        save_json(checkpoint_path.parent / "persist_mtp_run_metadata.json", result)
        print(f"saved checkpoint: {checkpoint_path}")
        print(f"saved results: {config['output']['results']}, {config['output']['test_results']}")
        print(f"saved conflict log: {conflict_log_path}")


if __name__ == "__main__":
    main()
