# Data

The project uses **WikiText-2 Raw** through the Hugging Face `datasets` library:

- Dataset: `Salesforce/wikitext`
- Configuration: `wikitext-2-raw-v1`
- Tokenizer: `gpt2`
- Block size: 256 tokens
- Splits used: train, validation, test

No dataset files are committed. They are downloaded and cached on first use by `data/wikitext.py` and the `datasets` library.

## Pipeline

For each split, the original notebook:

1. concatenates the split's documents with `"\n\n"`;
2. tokenises the concatenated string with the GPT-2 tokenizer;
3. truncates leftover tokens that do not fill a complete 256-token block;
4. reshapes the remainder to `[n_blocks, 256]`.

The resulting shapes recorded in the archived notebook are:

| Split | Blocks | Tokens |
|---|---:|---:|
| Train | 9,486 | 2,428,416 |
| Validation | 980 | 250,880 |
| Test | 1,123 | 287,488 |

The reconstruction in `data/wikitext.py` follows the same procedure. `make_blocks_from_ids` is tested without network access.

## License and attribution

WikiText-2 is distributed by Salesforce under the dataset card's **CC BY-SA 3.0** and **GFDL** terms. See the [dataset card](https://huggingface.co/datasets/Salesforce/wikitext) and the original paper:

> S. Merity, C. Xiong, J. Bradbury, and R. Socher. "Pointer Sentinel Mixture Models." arXiv:1609.07843, 2016. https://arxiv.org/abs/1609.07843

If you redistribute derived text or models, check the dataset and GPT-2 license terms. This repository only provides code and derived numerical results.

## Reproducing the block construction

```python
from data.wikitext import load_wikitext_blocks

blocks, tokenizer = load_wikitext_blocks()
print({name: tuple(tensor.shape) for name, tensor in blocks.items()})
```

The first run downloads the dataset and tokenizer. Set `HF_HOME` or the `cache_dir` argument to control the cache location.
