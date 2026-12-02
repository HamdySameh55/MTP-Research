# Architecture

This document describes the reconstructed Phase 1 models and how they map to the original notebook. The implementation is deliberately small: a GPT-2 backbone, a next-token objective, and one auxiliary residual head for offset `+2`.

## High-level diagram

```text
token ids x
    │
    ▼
┌─────────────────────────────────────────────┐
│ shared GPT-2 Transformer (12 blocks)        │
│  hidden states h ∈ R^{B×T×768}              │
└─────────────────────┬───────────────────────┘
                      │
        ┌─────────────┴──────────────┐
        │                            │
        ▼                            ▼
  lm_head(h)                ResidualHead(h)
  offset +1                 h + GELU(W₂h + b₂)
        │                            │
        ▼                            ▼
  logits head 1                lm_head(...)
  [B,T,50257]                  offset +2
                                     │
                                     ▼
                              logits head 2
                              [B,T,50257]
```

Both heads reuse the same tied language-model projection. Head 1 is the original GPT-2 head. Head 2 differs only by the residual hidden-state transformation.

## Base NTP

`models/base_ntp.py` wraps a Hugging Face `GPT2LMHeadModel`:

- `self.transformer` is the GPT-2 body.
- `self.lm_head` is the language-model head.
- `lm_head.weight` is tied to `transformer.wte.weight`.
- `forward(input_ids, attention_mask=None, labels=None)` returns `CausalLMOutput(logits, loss)`.
- When `labels` are supplied, the loss is the standard shift: logits at `t` predict `labels[t+1]`.

The wrapper deliberately keeps the `transformer.*` key prefix so the archived `base_ntp.pt` state dict loads without key remapping.

## Standard MTP

`models/mtp_model.py` implements the final cell-6 model:

```python
class ResidualHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.fc = nn.Linear(hidden_size, hidden_size)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, hidden):
        return hidden + F.gelu(self.fc(hidden))
```

```python
class GPT2MTP(nn.Module):
    def __init__(self, gpt2, k=2):
        self.backbone = gpt2.transformer
        self.lm_head = gpt2.lm_head
        self.extra = nn.ModuleList([ResidualHead(d) for _ in range(k - 1)])

    def forward(self, input_ids, attention_mask=None):
        h = self.backbone(input_ids, attention_mask=attention_mask).last_hidden_state
        outputs = [self.lm_head(h)]
        for block in self.extra:
            outputs.append(self.lm_head(block(h)))
        return outputs
```

Properties:

- `k=2` in Phase 1; `k>=2` is enforced.
- Head 1 predicts offset `+1`; head 2 predicts offset `+2`.
- At initialisation, `ResidualHead` is an exact identity because both `fc.weight` and `fc.bias` are zero. The auxiliary head therefore starts as a copy of the primary head.
- The `backbone.*` key prefix matches the archived `standard_mtp.pt` state dict.
- `extra.0.fc.*` adds 590,592 parameters.

### Why this variant, not cell 5

Cell 5 of the notebook contains an earlier `GPT2MTP` whose extra head is:

```python
nn.Sequential(nn.Linear(d, d), nn.GELU())
```

That block has no residual connection and no zero initialisation. It was replaced by the final cell-6 implementation above. The repository reconstructs the final model. The obsolete variant is documented in `reports/Notebook_Audit.md` but is not used in any reported result or test.

## Objectives and masking

`models/objectives.py` provides:

- `build_mtp_targets(labels, k)`: for offset `i`, target `[t] = labels[t+i]`, with the final `i` positions set to `-100`.
- `per_head_cross_entropy(logits, input_ids)`: mean cross-entropy for each head over its valid positions.
- `mtp_loss(logits, input_ids, weights)`: `sum_i weights[i] * CE_i`.
- `causal_lm_loss(logits, input_ids)`: the standard shifted next-token loss.

The `-100` ignore index is propagated from padded input positions and skipped by `torch.nn.functional.cross_entropy`. A head with no valid targets raises a clear error rather than returning NaN.

The Phase 1 weights are `[1.0, 0.5]`. They are coefficients on per-head mean losses, not a normalised distribution.

## Parameter accounting

| Model | Unique trainable parameters | State-dict tensor entries |
|---|---:|---:|
| Base NTP | 124,439,808 | 163,037,184 |
| Standard MTP | 125,030,400 | 163,627,776 |

The state-dict counts double-count the tied embedding/lm-head matrix (`50,257 × 768 = 38,597,376`). They are useful for checkpoint auditing but not for model-size comparisons. The unique count comes from `sum(p.numel() for p in model.parameters())`, which visits the tied parameter once.

The extra head accounts for exactly:

```text
768 × 768 + 768 = 590,592 parameters
```

## Compatibility and invariants

- `BaseNTP.state_dict()` keys start with `transformer.` or `lm_head.`.
- `GPT2MTP.state_dict()` keys start with `backbone.`, `lm_head.`, or `extra.` and contain no `transformer.` keys.
- Both wrappers tie `lm_head.weight` to the token embedding.
- The reconstructed checkpoints load with `strict=True` into these wrappers.
- `tests/test_models.py` checks shapes, tieing, zero initialisation, and gradient flow using a tiny GPT-2; it never downloads pretrained weights.

## File map

| Path | Role |
|---|---|
| `models/base_ntp.py` | Baseline wrapper and shifted CE loss |
| `models/mtp_model.py` | Residual head and multi-head model |
| `models/objectives.py` | Target construction and losses |
| `data/wikitext.py` | WikiText-2 loading and block construction |
| `training/train_base.py` | Baseline training entry point |
| `training/train_mtp.py` | MTP training entry point |
| `evaluation/metrics.py` | Token-weighted evaluation |
| `evaluation/evaluate_checkpoints.py` | Checkpoint evaluation CLI |
| `evaluation/gradient_diagnostics.py` | Exploratory cosine-similarity diagnostic |
