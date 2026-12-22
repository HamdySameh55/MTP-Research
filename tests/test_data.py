"""Data-block construction tests (no network access required)."""

from __future__ import annotations

import pytest
import torch

from data.wikitext import concatenate_split_text, make_blocks_from_ids


def test_concatenate_split_text_uses_blank_line() -> None:
    assert concatenate_split_text(["a", "b", "c"]) == "a\n\nb\n\nc"


def test_make_blocks_truncates_incomplete_tail() -> None:
    ids = list(range(23))
    blocks = make_blocks_from_ids(ids, block_size=8)
    assert blocks.shape == (2, 8)
    assert blocks.tolist() == [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]]


def test_make_blocks_accepts_tensor_and_empty_input() -> None:
    tensor = torch.arange(16)
    assert make_blocks_from_ids(tensor, 8).shape == (2, 8)
    empty = make_blocks_from_ids(torch.empty(0, dtype=torch.long), 8)
    assert empty.shape == (0, 8)


def test_make_blocks_rejects_invalid_block_size() -> None:
    with pytest.raises(ValueError):
        make_blocks_from_ids([1, 2, 3], block_size=0)
