# Experimental Results

This report records the Phase 1 results used by the paper and README. Every headline number comes from the archived JSON/CSV artifacts in `results/`. The notebook's saved outputs are different and are treated as historical evidence only; see `Notebook_Audit.md`.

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
