"""Reproducible WikiText-2 Raw data pipeline.

The original notebook concatenated each split into one string, tokenised the
whole string with the GPT-2 tokenizer, truncated the leftover tokens that did
not fill a complete block, and reshaped the remainder into ``[n_blocks, 256]``.
This module reproduces that procedure and exposes the pure block-construction
function for testing without downloading the dataset.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch

DEFAULT_DATASET = "Salesforce/wikitext"
DEFAULT_CONFIG = "wikitext-2-raw-v1"
DEFAULT_TOKENIZER = "gpt2"
DEFAULT_BLOCK_SIZE = 256


def concatenate_split_text(texts: Iterable[str]) -> str:
    """Join a split's documents with the notebook's ``"\\n\\n"`` separator."""

    return "\n\n".join(texts)


def make_blocks_from_ids(ids: Sequence[int] | torch.Tensor, block_size: int) -> torch.Tensor:
    """Truncate token ids to whole blocks and reshape to ``[n_blocks, block_size]``.

    Leftover tokens that do not fill a complete block are dropped, matching the
    original notebook.  An empty result is returned as a tensor of shape
    ``(0, block_size)`` instead of raising an error.
    """

    if block_size <= 0:
        raise ValueError("block_size must be positive")

    tensor = torch.as_tensor(ids, dtype=torch.long).reshape(-1)
    n_blocks = tensor.numel() // block_size
    if n_blocks == 0:
        return torch.empty((0, block_size), dtype=torch.long)
    return tensor[: n_blocks * block_size].view(n_blocks, block_size)


def make_blocks(split, tokenizer, block_size: int = DEFAULT_BLOCK_SIZE) -> torch.Tensor:
    """Tokenise one Hugging Face split and return fixed-length blocks."""

    text = concatenate_split_text(split["text"])
    ids = tokenizer(text)["input_ids"]
    return make_blocks_from_ids(ids, block_size)


def load_wikitext_blocks(
    dataset_name: str = DEFAULT_DATASET,
    config_name: str = DEFAULT_CONFIG,
    tokenizer_name: str = DEFAULT_TOKENIZER,
    block_size: int = DEFAULT_BLOCK_SIZE,
    splits: Sequence[str] = ("train", "validation", "test"),
    cache_dir: str | None = None,
):
    """Load WikiText-2 Raw, tokenise the requested splits, and build blocks.

    Returns
    -------
    tuple[dict[str, torch.Tensor], tokenizer]
        A mapping from split name to a ``[n_blocks, block_size]`` tensor and
        the loaded GPT-2 tokenizer.
    """

    # Imports are local so that pure unit tests do not need the datasets cache.
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, cache_dir=cache_dir)
    dataset = load_dataset(dataset_name, config_name, cache_dir=cache_dir)

    blocks: dict[str, torch.Tensor] = {}
    for split_name in splits:
        if split_name not in dataset:
            raise KeyError(
                f"split '{split_name}' is not available; found {sorted(dataset.keys())}"
            )
        blocks[split_name] = make_blocks(dataset[split_name], tokenizer, block_size)
    return blocks, tokenizer
