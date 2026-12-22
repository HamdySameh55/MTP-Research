# Evaluation

## Headline protocol

Both models are evaluated on the same next-token task. For every complete 256-token block, the model sees tokens `x[0:T]`; the logits at position `t` are compared with `x[t+1]`. The final position is discarded.

For each batch:

```text
pred_logits = logits[:, :-1, :]
targets     = input_ids[:, 1:]
loss_sum    = sum of cross-entropy over all target positions
correct     = count(argmax(pred_logits) == targets)
tokens      = number of target positions
```

After all batches:

```text
loss        = total loss_sum / total tokens
perplexity  = exp(loss)
top1_acc    = total correct / total tokens
```

This is token-weighted. It is not an average of per-batch means, and it does not use the model's internal `loss` field. The implementation is in `evaluation/metrics.py`.

## MTP evaluation uses head 1 only

The MTP model returns two logits tensors. The headline metrics use `outputs[0]`, the original language-model head for offset `+1`. This makes the comparison with Base NTP like-for-like: both models are scored on next-token prediction, and the auxiliary head is a training signal rather than an inference requirement.

The other head is not silently averaged in. A separate per-head evaluation can be added for diagnostic purposes; the archived run does not contain a full per-head validation table.

## Splits

- Validation: 980 blocks, used for reporting and diagnostics.
- Test: 1,123 blocks, reported once. It was not used for hyperparameter selection or model selection.

The evaluation batch size is 8, matching the archived test evaluation. The notebook's baseline `evaluate` default was 16, but the archived test calls pass 8; the repository uses 8.

## Expected authoritative values

| Model | Split | Loss | Perplexity | Top-1 |
|---|---|---:|---:|---:|
| Base NTP | Validation | 3.199965056335034 | 24.531672955571043 | 0.4111924769907963 |
| Standard MTP | Validation | 3.255976166833921 | 25.9449287554967 | 0.40628651460584236 |
| Base NTP | Test | 3.1836995344665024 | 24.13588010736652 | 0.4155116721666405 |
| Standard MTP | Test | 3.239812584163786 | 25.528936771942675 | 0.4104237598868577 |

The JSON files in `results/` are the source of truth. Their values satisfy `perplexity = exp(loss)` to floating-point precision.

## Checkpoint evaluation

```bash
# Baseline
python -m evaluation.evaluate_checkpoints \
  --kind base \
  --checkpoint /path/to/base_ntp.pt \
  --split test \
  --batch-size 8

# MTP (primary head only)
python -m evaluation.evaluate_checkpoints \
  --kind mtp --k 2 \
  --checkpoint /path/to/standard_mtp.pt \
  --split test \
  --batch-size 8
```

The loader builds the architecture from the GPT-2 configuration and loads the state dict with `strict=True` and `weights_only=True`. The large checkpoints are not in the repository; see `checkpoints/README.md`.

## Gradient diagnostic (exploratory)

`evaluation/gradient_diagnostics.py` reproduces the notebook's cell 24/25 diagnostic:

1. sample validation batches;
2. compute the offset `+1` and offset `+2` losses;
3. for each Transformer block, take the gradient of each loss with respect to that block's parameters;
4. flatten and compute cosine similarity;
5. report the mean and the fraction of batches with negative similarity.

This is a diagnostic, not a training objective. It does not establish that conflict causes a metric change, and the saved notebook table is not tied to the archived checkpoint. See `results/gradient_diagnostics_notebook.json` for the transcribed table and caveats.

Example:

```bash
python -m evaluation.gradient_diagnostics \
  --checkpoint /path/to/standard_mtp.pt \
  --batches 5 --batch-size 2 \
  --output results/gradient_conflict_recomputed.json
```

## What not to do

- Do not compare an MTP auxiliary-head loss with a Base NTP next-token loss.
- Do not average per-batch perplexities; average token-level losses and exponentiate.
- Do not treat the test split as a tuning set.
- Do not describe the saved notebook output as the archived checkpoint's measurement.
- Do not claim statistical significance from a single run.
