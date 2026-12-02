"""Optional integrity tests for the large archived checkpoints.

The checkpoints are intentionally not committed to Git.  Set
``MTP_CHECKPOINT_DIR`` to the directory containing ``base_ntp.pt`` and
``standard_mtp.pt`` to run these tests, for example::

    $env:MTP_CHECKPOINT_DIR = "C:\\Users\\...\\MTP_Phase1_Backup"
    python -m pytest tests/test_checkpoints_optional.py

Without the environment variable the tests are skipped, so a fresh clone can
still run the full fast test suite.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

CHECKPOINT_DIR = os.environ.get("MTP_CHECKPOINT_DIR")
pytestmark = pytest.mark.skipif(
    not CHECKPOINT_DIR,
    reason="set MTP_CHECKPOINT_DIR to validate the large archived checkpoints",
)

BASE_SHA256 = "0da713c727a6fda6694dfce2fdf7ffdf678694e28a3627dc1cc4e3544f74c686"
MTP_SHA256 = "c14906615674880e1322bd748cd6e80157069f6037c79b004e1f82143f0e7ef0"


@pytest.fixture(scope="module")
def checkpoints() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    assert CHECKPOINT_DIR is not None
    base_path = Path(CHECKPOINT_DIR) / "base_ntp.pt"
    mtp_path = Path(CHECKPOINT_DIR) / "standard_mtp.pt"
    if not base_path.is_file() or not mtp_path.is_file():
        pytest.skip("archived checkpoints not found in MTP_CHECKPOINT_DIR")
    base = torch.load(base_path, map_location="cpu", weights_only=True)
    mtp = torch.load(mtp_path, map_location="cpu", weights_only=True)
    return base, mtp


def test_checkpoint_key_counts_and_prefixes(
    checkpoints: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]],
) -> None:
    base, mtp = checkpoints
    assert len(base) == 149
    assert len(mtp) == 151
    assert all(key.startswith(("transformer.", "lm_head.")) for key in base)
    assert all(key.startswith(("backbone.", "lm_head.", "extra.")) for key in mtp)


def test_extra_head_is_nonzero_after_training(
    checkpoints: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]],
) -> None:
    _base, mtp = checkpoints
    assert torch.is_tensor(mtp["extra.0.fc.weight"])
    assert torch.is_tensor(mtp["extra.0.fc.bias"])
    assert float(mtp["extra.0.fc.weight"].abs().sum()) > 0
    assert float(mtp["extra.0.fc.bias"].abs().sum()) > 0


def test_checkpoint_weights_are_finite_and_fp32(
    checkpoints: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]],
) -> None:
    for state_dict in checkpoints:
        for tensor in state_dict.values():
            assert tensor.dtype == torch.float32
            assert not torch.isnan(tensor).any()
            assert not torch.isinf(tensor).any()


def test_embeddings_and_lm_head_are_tied(
    checkpoints: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]],
) -> None:
    base, mtp = checkpoints
    assert torch.equal(base["transformer.wte.weight"], base["lm_head.weight"])
    assert torch.equal(mtp["backbone.wte.weight"], mtp["lm_head.weight"])
