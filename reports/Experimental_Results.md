# Experimental Results

This report records the Phase 1 results used by the paper and README. Every headline number comes from the archived JSON/CSV artifacts in `results/`. The notebook's saved outputs are different and are treated as historical evidence only; see `Notebook_Audit.md`.

> **Update (Phase 2, December 2026):** Sections 1–9 below are the archived Phase 1 audit and are
> unchanged. **Section 10** records the full Phase 2 / Phase 2b study (8 conditions × up to 3 seeds,
> 22 jobs) and both inference-acceleration bonus attempts. Phase 2 numbers supersede Phase 1 for all
> headline claims; see `PROJECT_REPORT.md` for the narrative and `paper/MTP_Phase2_Paper.md` for the
> publication version.

## 1. Provenance

| Item | Value |
|---|---|
| Dataset | WikiText-2 Raw (`Salesforce/wikitext`, `wikitext-2-raw-v1`) |
| Tokenizer | GPT-2 byte-pair tokenizer |
| Base model | Pretrained GPT-2 (124M configuration) |
| Block size | 256 |
| Train / validation / test blocks | 9,486 / 980 / 1,123 |
| Batch size | 8 |
| Optimiser | AdamW, lr 5e-5, weight decay 0.01, betas (0.9, 0.999), eps 1e-8 |
| Epochs | 1 |
| Optimiser steps | 1,186 |
| Precision | FP16 CUDA autocast with dynamic loss scaling |
| Seed | 42 |
| MTP heads | 2 (offset +1, offset +2) |
| MTP loss weights | [1.0, 0.5] |
| Hardware | Single CUDA GPU; model not recorded |

The run was not repeated for this repository. The reconstructed code was tested on CPU for correctness; the numerical values are the archived artifacts.

## 2. Authoritative results

| Model | Split | Loss | Perplexity | Top-1 accuracy |
|---|---|---:|---:|---:|
| Base NTP | Validation | 3.199965056335034 | 24.531672955571043 | 0.4111924769907963 |
| Standard MTP | Validation | 3.255976166833921 | 25.9449287554967 | 0.40628651460584236 |
| Base NTP | Test | 3.1836995344665024 | 24.13588010736652 | 0.4155116721666405 |
| Standard MTP | Test | 3.239812584163786 | 25.528936771942675 | 0.4104237598868577 |

All four files satisfy `perplexity = exp(loss)` to the recorded precision. The CSV matches the JSON values exactly.

## 3. Derived differences

MTP minus Base:

| Quantity | Validation | Test |
|---|---:|---:|
| Loss (nats) | +0.056011110498887 | +0.056113049697284 |
| Loss (%) | +1.750366316907131% | +1.7625108490863424% |
| Perplexity | +1.413255799925657 | +1.393056664575655 |
| Perplexity (%) | +5.760943423977585% | +5.771725159303299% |
| Top-1 (percentage points) | −0.49059623849539435 | −0.508791227978278 |
| Top-1 (relative) | −1.1931060657667998% | −1.2244932262076813% |

The baseline is better on all six quality comparisons. The differences are small in absolute terms but consistent across splits. No confidence intervals or significance tests are available because there is one run per model.

## 4. Training cost

| Quantity | Base NTP | Standard MTP | Difference |
|---|---:|---:|---:|
| Training time (s) | 289.5 | 349.0 | +59.5 (+20.552677029360964%) |
| Peak allocated GPU memory (GB) | 5.04 | 6.77 | +1.73 (+34.325396825396815%) |
| Unique parameters | 124,439,808 | 125,030,400 | +590,592 (+0.4746005394029584%) |

The extra head is exactly `768 × 768 + 768 = 590,592` parameters. The raw state-dict entry counts are 163,037,184 and 163,627,776 because the tied embedding matrix is stored twice; those are not unique parameter counts.

The GPU model is not recorded, so the time and memory values are device-specific.

## 5. Gradient diagnostic (exploratory)

These values are transcribed from the original notebook's saved output (cell 25), not recomputed from the archived checkpoint. The notebook does not record a run identifier linking them to `standard_mtp.pt`.

| Layer | Mean cosine | Conflict batches | Conflict rate |
|---:|---:|---:|---:|
| 0 | 0.4276 | 0/5 | 0% |
| 1 | 0.4929 | 0/5 | 0% |
| 2 | 0.4043 | 0/5 | 0% |
| 3 | 0.4170 | 0/5 | 0% |
| 4 | 0.3919 | 0/5 | 0% |
| 5 | 0.3824 | 0/5 | 0% |
| 6 | 0.3834 | 0/5 | 0% |
| 7 | 0.3344 | 0/5 | 0% |
| 8 | 0.1954 | 0/5 | 0% |
| 9 | 0.1385 | 1/5 | 20% |
| 10 | 0.0467 | 3/5 | 60% |
| 11 | −0.1037 | 4/5 | 80% |

Single-batch check (cell 24): head 1 loss `2.843501567840576`, head 2 loss `5.145580768585205`, layer-11 cosine `−0.217122`, one conflicting layer out of twelve.

Interpretation: alignment declines with depth. The final block is negative on average, and four of five checked batches show a negative cosine. This is a useful hypothesis-generating observation, not evidence that conflict caused the quality gap. The diagnostic uses five small validation batches and no intervention.

## 6. Figures

- `reports/figures/paper_quality_panel.png` — loss, perplexity, accuracy (paper Figure 1)
- `reports/figures/quality_comparison.png` — loss/perplexity detail
- `reports/figures/accuracy_comparison.png` — accuracy detail
- `reports/figures/efficiency_comparison.png` — training time and peak memory (paper Figure 2)
- `reports/figures/gradient_alignment.png` — layer-wise cosine similarity (paper Figure 3)

The paper figure is a compact three-panel version. All numbers are read from `results/*.json` by `scripts/make_figures.py`.

## 7. Notebook output discrepancy

The notebook's saved outputs are from a different execution. Examples:

| Quantity | Notebook saved output | Authoritative file |
|---|---:|---:|
| Base validation loss | 3.1999037388392857 | 3.199965056335034 |
| Base test loss | 3.183615936774309 | 3.1836995344665024 |
| MTP validation loss | 3.2559731226474966 | 3.255976166833921 |
| Base training time | 278.8 s | 289.5 s |
| MTP training time | 333.4 s | 349.0 s |
| MTP peak memory | 6.78 GB | 6.77 GB |

The notebook is internally inconsistent too: one saved comparison shows `284.0 s` and `5.03 GB` for Base, while cell 33 shows `278.8 s` and `5.04 GB`. The archived CSV has `289.5 s` and `5.04 GB`.

Decision: the JSON/CSV files are authoritative because they match the supplied reference values, are mutually consistent, and satisfy the perplexity identity. The notebook output is retained in `results/notebook_saved_outputs.json` for transparency.

## 8. Verification performed

- ZIP test and SHA-256 comparison: seven entries, exact match, no extras or missing files.
- Checkpoints loaded with `weights_only=True`: 149/151 tensors, all float32, no NaN/Inf, tied embeddings, non-zero auxiliary head.
- Result JSON files compared exactly with the supplied reference values.
- CSV compared with JSON.
- `pytest`: objective, model, metric, data, result, config, notebook, and optional checkpoint tests.
- Paper PDF generated from Markdown and inspected page by page for layout and equation rendering.

## 9. Interpretation

Within this one-epoch, 256-token, WikiText-2 protocol, the auxiliary MTP objective did not improve next-token quality, and it increased training cost. The result does not establish that MTP is ineffective in general. Candidate explanations include the short training budget, short context, fixed auxiliary weight, primary-head-only evaluation, and late-layer optimisation interference. The data do not distinguish among them. See Section 6 of the paper for the full discussion and Section 9 for the unimplemented Phase 2 proposal.

---

## 10. Phase 2 / Phase 2b results (December 2026)

**Provenance.** All Phase 2 numbers come from the matched v2 run: `notebooks/PERSIST_MTP_Phase2.ipynb`,
22 jobs on 2× Kaggle T4, same protocol as Phase 1 except **FP32** (no autocast), one epoch, batch 8,
block 256, AdamW lr 5e-5 / wd 0.01, seeds {42, 123, 7}. Per-job artifacts (`v2/job_results/*.json`,
checkpoints, logs, CSVs, figures) are archived in HF repo `AdhamAshraf/persist-mtp-checkpoints` under
`v2/` and mirrored in this repository's `results/`. Identical splits (9,486 / 980 / 1,123 blocks),
tokenizer, and evaluation (token-weighted loss, PPL = exp(loss), primary-head top-1) across all
conditions — differences are attributable to the method only.

### 10.1 Conditions (what actually ran)

| ID | Condition | Seeds |
|----|-----------|-------|
| A | Base NTP | 42/123/7 |
| B | Standard MTP (aux weight 0.5 fixed) | 42/123/7 |
| C | Immediate PCGrad (every negative batch), final 4 layers | 42 |
| D | PERSIST-MTP, final 4 layers (Phase 2 proposal) | 42/123/7 |
| E | PERSIST-MTP, all 12 shared layers | 42/123/7 |
| G | Standard MTP + norm-balanced aux weighting | 42/123/7 |
| H | PERSIST-MTP + norm-balanced aux weighting (full recipe) | 42/123/7 |
| I | Standard MTP + Adam-aware sign masking | 42/123/7 |

### 10.2 Single-seed (seed 42)

| Condition | Val loss | Val PPL | Val top-1 | Test PPL | Train time | Peak mem | Proj. events |
|---|---|---|---|---|---|---|---|
| A Base NTP | 3.2016 | **24.57** | **0.4114** | **24.19** | 724 s | 5.49 GB | — |
| B Standard MTP | 3.2547 | 25.91 | 0.4064 | 25.51 | 1,791 s | 6.85 GB | 0 |
| C Immediate PCGrad | 3.2553 | 25.93 | 0.4057 | 25.52 | 1,889 s | 6.85 GB | 4,601 |
| D PERSIST (proposal) | 3.2550 | 25.92 | 0.4056 | 25.51 | 1,812 s | 6.85 GB | 4,596 |
| E PERSIST all-layers | 3.2522 | 25.85 | 0.4060 | 25.44 | 1,931 s | 8.07 GB | 7,900 |
| G Balanced weighting | 3.2340 | 25.38 | 0.4084 | 24.98 | 1,698 s | 6.85 GB | 0 |
| **H PERSIST + balanced** | **3.2328** | **25.35** | 0.4082 | **24.95** | 1,690 s | 6.85 GB | 4,497 |
| I Sign mask | 3.2723 | 26.37 | 0.4033 | 25.97 | 1,672 s | 6.85 GB | 4,740 |

### 10.3 Multi-seed (seeds 42/123/7, mean ± sample std)

| Condition | Val PPL | Test PPL | Val top-1 |
|---|---|---|---|
| A Base NTP | **24.558 ± 0.021** | **24.153 ± 0.025** | **0.4118** |
| B Standard MTP | 25.938 ± 0.027 | 25.540 ± 0.034 | 0.4064 |
| D PERSIST | 25.960 ± 0.031 | 25.559 ± 0.037 | 0.4058 |
| E PERSIST all-layers | 25.889 ± 0.034 | 25.482 ± 0.040 | 0.4061 |
| G Balanced weighting | 25.384 ± 0.011 | 24.984 ± 0.013 | 0.4086 |
| **H PERSIST + balanced** | **25.363 ± 0.009** | **24.959 ± 0.009** | **0.4085** |
| I Sign mask | 26.397 ± 0.022 | 25.990 ± 0.017 | 0.4035 |

### 10.4 Paired per-seed deltas (Δ val PPL, negative = better)

| Comparison | Δ (mean ± std) | Per-seed | Reading |
|---|---|---|---|
| G − B (weighting alone) | **−0.554 ± 0.023** | −0.531, −0.577, −0.554 | dominant effect, all seeds |
| H − G (pure PERSIST, matched weighting) | **−0.021 ± 0.013** | −0.030, −0.027, −0.006 | small but consistent, all seeds |
| H − B (full recipe) | **−0.575 ± 0.025** | −0.561, −0.604, −0.560 | best MTP vs standard |
| E − B (all-layer PERSIST) | **−0.049 ± 0.014** | −0.065, −0.045, −0.037 | consistent small win |
| D − B (proposal as specified) | +0.022 ± 0.015 | +0.008, +0.021, +0.038 | neutral |
| I − B (sign mask) | **+0.460 ± 0.042** | +0.461, +0.418, +0.501 | harmful |
| B − A (standard MTP vs base) | +1.380 ± 0.059 | | Phase-1 gap reproduces |
| H − A (best MTP vs base) | +0.805 ± 0.034 | | gap halved, not closed |

### 10.5 Inference-acceleration bonus (both attempts; fast attention submitted)

**Speculative decoding** (`gpt2` target + `distilgpt2` draft, 15 prompts, greedy, KV cache on, T4):

| Budget | Baseline (cached) | Speculative | Speedup | Exact match |
|---|---|---|---|---|
| 32 tok | 0.290 s · 110.5 tok/s · 0.51 GB | 0.492 s · 65.0 tok/s · 0.87 GB | **0.589×** | 15/15 |
| 128 tok | 1.122 s · 114.1 tok/s · 0.52 GB | 1.569 s · 81.6 tok/s · 0.88 GB | **0.715×** | 15/15 |

KV-cache control (cached vs uncached): 0.971× @32, 1.041× @128, 15/15 match — validates the
cached baseline. Lossless but slower: at batch 1 / short prompts / 124M target, the draft's cost
exceeds the accepted-prefix savings. Source: `phase2_bonus_inference.json`.

**Fast attention (submitted)** — identical GPT-2 weights loaded twice (`attn_implementation` eager vs
sdpa, SHA-256 state-dict hash asserted equal), strict FP32, CUDA-synchronised median-of-3, alternating
order; probe: FlashAttention unavailable (T4, SM 7.5), memory-efficient fused kernel available:

| Budget | Eager | SDPA | Speedup | Throughput | Peak mem | Token agreement |
|---|---|---|---|---|---|---|
| 32 tok | 5.686 s · 84.4 tok/s | 4.794 s · 100.1 tok/s | **1.186×** | +18.6% | 1.771 GB = 1.771 GB | **100%** |
| 128 tok | 22.651 s · 84.8 tok/s | 19.374 s · 99.1 tok/s | **1.169×** | +16.9% | 1.778 GB = 1.778 GB | **100%** |

Quality: WikiText-2 val PPL **28.7703 vs 28.7703 (Δ = 0.0000)**, max |Δlogits| = 6.9e-05, 100%
greedy agreement. Context sweep (gen 64): 1.190× @ L=128, 1.225× @ L=512, 1.207× @ L=960.
Matched FP16: 1.199×/1.168× but agreement drops (95.2%/86.0% of tokens) — FP32 is the operating
point. Source: `phase2_bonus_fast_attention.json`; notebook `notebooks/BONUS_Fast_Attention.ipynb`.
