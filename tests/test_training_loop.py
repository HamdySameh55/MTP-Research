"""Smoke test for the shared training loop using a tiny CPU model."""

from __future__ import annotations

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from models.base_ntp import BaseNTP
from training.common import build_optimizer, make_grad_scaler, train_one_epoch


def test_train_one_epoch_runs_and_returns_finite_loss() -> None:
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=31, n_positions=8, n_embd=16, n_layer=1, n_head=2, n_inner=32)
    model = BaseNTP(GPT2LMHeadModel(config))
    blocks = torch.randint(0, 31, (5, 8))
    optimizer = build_optimizer(model, learning_rate=5e-4)
    scaler = make_grad_scaler(torch.device("cpu"))

    def loss_fn(current_model, batch):
        logits = current_model(batch).logits
        return torch.nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.size(-1)),
            batch[:, 1:].reshape(-1),
        )

    summary = train_one_epoch(
        model,
        blocks,
        batch_size=2,
        optimizer=optimizer,
        scaler=scaler,
        device=torch.device("cpu"),
        loss_fn=loss_fn,
        seed=42,
        log_every=1,
        max_steps=2,
    )
    assert summary["steps_run"] == 2
    assert summary["total_steps_in_epoch"] == 3
    assert summary["elapsed_seconds"] >= 0
    assert summary["final_step_loss"] is not None
    assert torch.isfinite(torch.tensor(summary["final_step_loss"]))
