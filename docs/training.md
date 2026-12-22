# Training

The training scripts recreate the final notebook's optimisation protocol. They are provided for reproducibility and extension; the numerical results in this repository are the archived Phase 1 artifacts and were not regenerated.

## Shared configuration

| Setting | Value |
|---|---|
| Dataset | WikiText-2 Raw (`Salesforce/wikitext`, `wikitext-2-raw-v1`) |
| Tokenizer | GPT-2 |
| Block size | 256 |
| Batch size | 8 blocks |
| Learning rate | 5e-5 |
| Optimizer | AdamW |
| Weight decay | 0.01 |
| Betas | (0.9, 0.999) |
| Epsilon | 1e-8 |
| Epochs | 1 |
| Seed | 42 |
| Precision | FP16 autocast on CUDA, dynamic loss scaling |
| Evaluation batch size | 8 |
| Optimizer steps | 1,186 (`ceil(9486 / 8)`) |

The notebook passed only `lr=5e-5` to `torch.optim.AdamW`, so the remaining values are PyTorch defaults. The reconstruction makes them explicit in `configs/*.yaml` and `training/common.py`.

## Data order

For each model, the training loop creates a CPU permutation of the 9,486 training blocks:

```python
order = torch.randperm(
    len(train_blocks),
    generator=torch.Generator().manual_seed(42),
)
```

Both experiments use the same seed and the same block order. The permutation is over blocks, not tokens, and there is no shuffling within a block. The last batch contains 6 blocks because 9,486 is not divisible by 8.

## Baseline loop

`training/train_base.py`:

1. seeds Python, NumPy, PyTorch, and CUDA;
2. loads WikiText-2 and constructs blocks;
3. loads pretrained `gpt2`;
4. builds AdamW with the explicit defaults;
5. for each batch, computes the shifted next-token cross-entropy under FP16 autocast;
6. performs `scaler.scale(loss).backward()`, `scaler.step(optimizer)`, `scaler.update()`;
7. evaluates validation and test metrics;
8. saves the state dict and JSON result files.

The loss is:

```python
logits = model(batch).logits
loss = F.cross_entropy(
    logits[:, :-1, :].reshape(-1, logits.size(-1)),
    batch[:, 1:].reshape(-1),
)
```

## MTP loop

`training/train_mtp.py` follows the same structure, but:

- constructs `GPT2MTP(k=2)` from a fresh pretrained GPT-2;
- uses `mtp_loss(outputs, batch, [1.0, 0.5])`;
- evaluates only head 0 (offset `+1`) for the headline metrics.

The per-head loss is the mean over each head's valid positions. The weighted objective is not divided by the sum of weights:

```text
L = 1.0 * CE(head 1) + 0.5 * CE(head 2)
```

## Seeding and reproducibility

The seed controls:

- Python's `random`;
- NumPy;
- PyTorch CPU and CUDA random number generators;
- the block permutation.

It does not guarantee bitwise reproducibility across different GPU models, CUDA/cuDNN versions, PyTorch versions, or pretrained-weight revisions. The original GPU model is not recorded in the notebook or backup artifacts, so an exact hardware-level reproduction cannot be promised. The archived artifacts remain the authoritative record.

The MTP model is created from a fresh pretrained GPT-2 after the baseline finishes. It does not continue from the baseline checkpoint; this matches the notebook and ensures both models start from the same pretrained weights.

## Commands

```bash
# From the repository root, with the environment installed.
python -m training.train_base --config configs/base_ntp.yaml
python -m training.train_mtp  --config configs/standard_mtp.yaml
```

Smoke tests (not the reported experiment):

```bash
python -m training.train_base --config configs/base_ntp.yaml --max-steps 1 --max-eval-batches 1 --no-save
python -m training.train_mtp  --config configs/standard_mtp.yaml --max-steps 1 --max-eval-batches 1 --no-save
```

On CPU, autocast and the gradient scaler are disabled; the same code path remains runnable for small tests. A full CPU training run is not recommended.

## Outputs

| Config | Checkpoint | Validation JSON | Test JSON |
|---|---|---|---|
| `configs/base_ntp.yaml` | `checkpoints/base_ntp.pt` | `results/base_results.json` | `results/base_test_results.json` |
| `configs/standard_mtp.yaml` | `checkpoints/standard_mtp.pt` | `results/mtp_results.json` | `results/mtp_test_results.json` |

The scripts also write `base_run_metadata.json` / `mtp_run_metadata.json` and JSONL step logs under `checkpoints/`. These are local run outputs and are gitignored. Do not overwrite the archived result JSON files with new runs without labelling the new provenance.

## What is intentionally not changed

- The data split and block construction.
- The one-epoch budget.
- The batch size, learning rate, and optimizer defaults.
- The `[1.0, 0.5]` loss weights.
- The two-head architecture and the zero-initialised residual head.

Changing any of these creates a new experiment, not a reproduction. The Phase 2 proposal in `docs/phase2_proposal.md` is separate and has not been implemented.
