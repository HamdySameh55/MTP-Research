"""Model-shape, tieing, residual-head, and gradient-flow tests.

These tests use a tiny randomly initialised GPT-2, so they never download
pretrained weights and run quickly on CPU.
"""

from __future__ import annotations

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from models.base_ntp import BaseNTP
from models.mtp_model import GPT2MTP, ResidualHead
from models.objectives import mtp_loss


@pytest.fixture()
def tiny_config() -> GPT2Config:
    return GPT2Config(
        vocab_size=37,
        n_positions=16,
        n_embd=32,
        n_layer=2,
        n_head=2,
        n_inner=64,
    )


@pytest.fixture()
def tiny_gpt2(tiny_config: GPT2Config) -> GPT2LMHeadModel:
    torch.manual_seed(0)
    return GPT2LMHeadModel(tiny_config)


def test_base_ntp_forward_and_loss(tiny_gpt2: GPT2LMHeadModel) -> None:
    model = BaseNTP(tiny_gpt2).eval()
    input_ids = torch.randint(0, 37, (2, 8))
    output = model(input_ids, labels=input_ids)
    assert output.logits.shape == (2, 8, 37)
    assert output.loss is not None
    assert torch.isfinite(output.loss)
    assert model.lm_head.weight is model.transformer.wte.weight
    assert model.num_parameters == sum(parameter.numel() for parameter in model.parameters())


def test_base_ntp_state_dict_keys(tiny_gpt2: GPT2LMHeadModel) -> None:
    state = BaseNTP(tiny_gpt2).state_dict()
    assert any(key.startswith("transformer.") for key in state)
    assert "lm_head.weight" in state
    assert not any(key.startswith("backbone.") for key in state)


def test_residual_head_is_identity_at_initialisation() -> None:
    head = ResidualHead(32)
    hidden = torch.randn(2, 5, 32)
    assert torch.equal(head.fc.weight, torch.zeros_like(head.fc.weight))
    assert torch.equal(head.fc.bias, torch.zeros_like(head.fc.bias))
    assert torch.equal(head(hidden), hidden)


def test_mtp_outputs_heads_and_state_dict(tiny_gpt2: GPT2LMHeadModel) -> None:
    model = GPT2MTP(tiny_gpt2, k=3).eval()
    input_ids = torch.randint(0, 37, (2, 8))
    outputs = model(input_ids)
    assert isinstance(outputs, list)
    assert len(outputs) == 3
    assert all(logits.shape == (2, 8, 37) for logits in outputs)
    assert model.lm_head.weight is model.backbone.wte.weight
    state = model.state_dict()
    assert "backbone.wte.weight" in state
    assert "extra.0.fc.weight" in state
    assert "extra.1.fc.weight" in state
    assert not any(key.startswith("transformer.") for key in state)


def test_mtp_requires_at_least_two_heads(tiny_gpt2: GPT2LMHeadModel) -> None:
    with pytest.raises(ValueError):
        GPT2MTP(tiny_gpt2, k=1)


def test_gradient_flow_through_both_heads(tiny_gpt2: GPT2LMHeadModel) -> None:
    model = GPT2MTP(tiny_gpt2, k=2)
    input_ids = torch.randint(0, 37, (2, 8))
    backbone_weight = model.backbone.h[0].attn.c_attn.weight
    extra_weight = model.extra[0].fc.weight

    def grad_abs_sum(parameter: torch.nn.Parameter) -> float:
        return 0.0 if parameter.grad is None else float(parameter.grad.abs().sum().item())

    model.zero_grad()
    mtp_loss(model(input_ids), input_ids, [1.0, 0.5]).backward()
    assert grad_abs_sum(backbone_weight) > 0
    assert grad_abs_sum(extra_weight) > 0

    model.zero_grad()
    mtp_loss(model(input_ids), input_ids, [1.0, 0.0]).backward()
    assert grad_abs_sum(backbone_weight) > 0
    assert grad_abs_sum(extra_weight) == 0

    model.zero_grad()
    mtp_loss(model(input_ids), input_ids, [0.0, 1.0]).backward()
    assert grad_abs_sum(backbone_weight) > 0
    assert grad_abs_sum(extra_weight) > 0
