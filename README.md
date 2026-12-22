# AIE417 MTP Research — Phase 1 + Phase 2 (PERSIST-MTP) + Bonus

**Author:** AIE417 Project Team

This repository contains the complete AIE417/AIE418 final-project study of **multi-token prediction
(MTP)** for a GPT-2 causal language model on WikiText-2: the archived Phase 1 baseline study, the
Phase 2 **PERSIST-MTP** method with a full 8-condition × 3-seed ablation programme (22 training
jobs), two inference-acceleration bonus attempts, a live Gradio demonstration, and all reports,
papers, and reproducibility artifacts.

> **Phase 1 (archived, complete):** two-head standard MTP vs. matched Base NTP, one-epoch WikiText-2
> training, artifact audit, gradient diagnostic — MTP *loses* (val PPL 25.94 vs 24.53) and the
> diagnostic points at late-layer gradient conflict.
>
> **Phase 2 (complete):** PERSIST-MTP — persistence-aware selective gradient projection — plus
> norm-balanced auxiliary weighting, evaluated as 8 conditions × {42, 123, 7} seeds under a matched
> budget, with ablations, multi-seed stability, an IEEE paper, and this repository's reports.
>
> **Bonus (+5, submitted):** **fast attention** — PyTorch SDPA fused kernels vs. eager attention on
> hash-identical weights: **1.18× end-to-end speedup, zero measured quality loss**. Speculative
> decoding was attempted first and is documented as a rigorous negative result (0.59×–0.72×).

## Headline results

**Phase 2 (the current study, FP32, 3 seeds, matched protocol):**

| Condition | Val PPL (mean ± std) | Test PPL | Val top-1 |
|---|---|---|---|
| A Base NTP | **24.558 ± 0.021** | **24.153 ± 0.025** | **0.4118** |
| B Standard MTP | 25.938 ± 0.027 | 25.540 ± 0.034 | 0.4064 |
| G MTP + balanced weighting | 25.384 ± 0.011 | 24.984 ± 0.013 | 0.4086 |
| **H PERSIST + balanced (best)** | **25.363 ± 0.009** | **24.959 ± 0.009** | **0.4085** |
| I MTP + sign mask | 26.397 ± 0.022 | 25.990 ± 0.017 | 0.4035 |

Paired per-seed deltas (val PPL, negative = better):

| Comparison | Δ | Reading |
|---|---|---|
| G − B (weighting alone) | **−0.554 ± 0.023** | dominant effect, all seeds |
| H − G (pure PERSIST, matched weighting) | **−0.021 ± 0.013** | small but consistent, all seeds |
| H − B (full recipe) | **−0.575 ± 0.025** | best MTP vs standard |
| D − B (proposal as originally specified) | +0.022 ± 0.015 | neutral (honest negative) |
| I − B (sign mask) | +0.460 ± 0.042 | harmful |
| H − A (best MTP vs base) | +0.805 ± 0.034 | Phase-1 gap halved, not closed |

**Bonus (submitted: fast attention):** eager vs SDPA on SHA-256-identical GPT-2 weights, FP32,
15 prompts: **1.186× @32 tok / 1.169× @128 tok**, WikiText-2 val PPL **28.7703 vs 28.7703
(Δ = 0.0000)**, 100% greedy token agreement, equal peak memory. Context sweep: 1.19×/1.23×/1.21×
at L = 128/512/960. Speculative decoding (documented negative): 0.589×/0.715×, lossless 15/15.

**Phase 1 (archived reference):** Base NTP val PPL **24.53** vs Standard MTP 25.94 (+5.76%),
+20.55% train time, +34.33% peak memory — the gap Phase 2 set out to close (and halved).

## What is in this repository

```text
MTP-Research/
├── README.md
├── LICENSE
├── PROJECT_GUIDE.md / .pdf         # complete plain-English project & defense guide
├── PROJECT_REPORT.md              # full project narrative: everything we tried
├── PROJECT_REPORT.pdf
├── requirements.txt / requirements-dev.txt / pyproject.toml
├── artifact_manifest.json
├── configs/
│   ├── base_ntp.yaml / standard_mtp.yaml / evaluation.yaml / archived_reference.yaml
│   ├── persist_mtp.yaml            # PERSIST-MTP, final 4 layers (D)
│   ├── persist_mtp_immediate.yaml  # immediate PCGrad (C)
│   ├── persist_mtp_all_layers.yaml # all-layer PERSIST (E)
│   ├── persist_mtp_monitor_only.yaml
│   ├── mtp_balanced_G.yaml         # norm-balanced auxiliary weighting (G)
│   ├── persist_mtp_balanced_H.yaml # PERSIST + norm-balanced weighting (H, best)
│   └── mtp_sign_mask_I.yaml        # Adam-aware sign masking ablation (I)
├── data/                           # WikiText-2 loader (Salesforce/wikitext)
├── models/
│   ├── base_ntp.py / mtp_model.py / objectives.py
│   ├── gradient_monitor.py         # rolling-window conflict monitor
│   └── projection.py               # selective gradient projection & sign masking
├── training/
│   ├── common.py / train_base.py / train_mtp.py
│   └── persist_mtp.py              # PERSIST-MTP entry point (all conditions C-I)
├── evaluation/                     # metrics, checkpoint eval, gradient diagnostics
├── tests/                          # incl. hand-computed projection/monitor tests (CPU)
├── notebooks/
│   ├── SELECTED_original.ipynb     # Phase 1 original (preserved, SHA-256 verified)
│   ├── Phase2_PERSIST_MTP_Experiments.ipynb      # 22 jobs, ablations, multi-seed, spec bonus
│   └── Bonus_Fast_Attention_SDPA_Benchmark.ipynb # SUBMITTED bonus: SDPA vs eager benchmark
├── results/                        # Phase 1 + Phase 2 JSON/CSV results & bonus JSONs
├── reports/
│   ├── Experimental_Results.md     # Phase 1 audit + Phase 2 full tables (§10)
│   ├── Reproducibility.md          # Phase 1 audit + Phase 2 protocol (§10)
│   ├── Notebook_Audit.md
│   ├── figures/                    # Phase 1 + Phase 2 comparison & conflict plots
│   └── paper/
│       ├── MTP_Phase1_Paper.md / .html / .pdf
│       └── MTP_Phase2_Paper.md / .pdf   # IEEE 2-column paper (both bonuses)
├── docs/                           # architecture, training, evaluation, phase2 proposal
├── hf_space/                       # Gradio demo app + static results page source
└── scripts/                        # build_paper, make_figures, verify_artifacts, ...
```

## The method: PERSIST-MTP

PERSIST-MTP separates **detection** from **intervention**. A rolling-window cosine monitor flags a
shared Transformer layer as *persistently conflicted* when its mean primary–auxiliary gradient cosine
stays below τ = 0 for 3 consecutive checks (window w = 50). Only then, and only when the current dot
product is negative, is the auxiliary gradient projected onto the normal plane of the primary
gradient (PCGrad-style, auxiliary only). The primary gradient is never modified; projection is
released when the window recovers.

The Phase 2b study added **norm-balanced auxiliary weighting** (replace the fixed aux weight 0.5
with a scheme scaling by relative per-step loss magnitudes, mean effective weight ≈ 0.34) and an
**Adam-aware sign-masking** ablation. The headline finding: *weighting dominates* (−0.55 PPL),
projection adds a smaller consistent refinement on top (−0.021 at matched weighting), the original
fixed-weight proposal is neutral, and sign masking is harmful.

Run the full study on Colab / Kaggle (no pre-downloads; installs its own deps):

```
notebooks/Phase2_PERSIST_MTP_Experiments.ipynb      # execute all cells on a GPU runtime
notebooks/Bonus_Fast_Attention_SDPA_Benchmark.ipynb # submitted bonus benchmark (~5-8 min)
```

Or train a single condition locally (e.g., Condition H, best recipe):

```
python -m training.persist_mtp --config configs/persist_mtp_balanced_H.yaml
```

## Bonus — inference acceleration (both attempts; fast attention submitted)

Both attempts use the same GPT-2 target, the same 15 prompts, budgets {32, 128} new tokens, greedy
decoding, KV cache on, and the same T4 GPU, with CUDA-synchronised median-of-3 timing.

1. **Speculative decoding** (documented negative): `distilgpt2` (6-layer, 82M) draft + `gpt2`
   target via Transformers assisted generation — lossless (15/15 exact) but **slower**
   (0.589×/0.715×): at batch 1 with a 124M target, the draft's cost exceeds the accepted-prefix
   savings. A KV-cache control (0.97×/1.04×) validates the cached baseline.
2. **Fast attention (SUBMITTED)**: identical weights loaded twice (`attn_implementation` eager vs
   sdpa) with the state-dict SHA-256 hash asserted equal; kernel probe first (FlashAttention needs
   SM 8.0+ — unavailable on T4/SM 7.5, where the memory-efficient fused kernel is used instead).
   **1.18× end-to-end, PPL Δ = 0.0000, 100% token agreement, equal memory** — see
   `notebooks/Bonus_Fast_Attention_SDPA_Benchmark.ipynb`.

## Live demonstration (discussion marks)

- **[AdhamAshraf/persist-mtp-demo](https://huggingface.co/spaces/AdhamAshraf/persist-mtp-demo)** —
  Gradio three-model comparison (Base NTP / Standard MTP / PERSIST-MTP) on free ZeroGPU.
- **[AdhamAshraf/persist-mtp-results](https://huggingface.co/spaces/AdhamAshraf/persist-mtp-results)** —
  static results page generated from the real run artifacts.
- **[AdhamAshraf/persist-mtp-checkpoints](https://huggingface.co/spaces/AdhamAshraf/persist-mtp-checkpoints)** —
  all 22 checkpoints + result JSONs + logs + CSVs + figures + both bonus JSONs.

## Deliverables map

| Deliverable | Where |
|---|---|
| Project explanation & defense guide (MD + PDF) | `PROJECT_GUIDE.md` / `PROJECT_GUIDE.pdf` |
| Full project report (MD + PDF) | `PROJECT_REPORT.md` / `PROJECT_REPORT.pdf` |
| IEEE paper (MD + PDF, 2-column) | `reports/paper/MTP_Phase2_Paper.md` / `.pdf` |
| Phase 1 paper (MD/HTML/PDF) | `reports/paper/MTP_Phase1_Paper.*` |
| Results tables (Phase 1 + Phase 2) | `reports/Experimental_Results.md`, `results/phase2_*` |
| Reproducibility (Phase 1 + Phase 2) | `reports/Reproducibility.md` |
| Submitted bonus notebook | `notebooks/Bonus_Fast_Attention_SDPA_Benchmark.ipynb` |
| Main study notebook (22 jobs) | `notebooks/Phase2_PERSIST_MTP_Experiments.ipynb` |

## Phase status

| Phase | Focus | Status |
|-------|-------|--------|
| Phase 1 | Base NTP + Standard MTP + improvement proposal | Complete (archived) |
| Phase 2 | PERSIST-MTP; 3-model comparison; 5 ablations; multi-seed; paper | Complete |
| Phase 2b | Weighting / sign-mask follow-ups after D ≈ B | Complete (22 jobs) |
| Bonus | Fast attention (submitted) + speculative decoding (documented) | Complete |
| Demo | Gradio three-model comparison on ZeroGPU + results page | Live |

## Code Attribution & AI-Assisted Development Disclosure

- **Original code:** `models/gradient_monitor.py`, `models/projection.py`, `training/persist_mtp.py`, `evaluation/gradient_diagnostics.py`, `hf_space/app.py`, all Phase 2 configs/tests, and the experiment/benchmark notebooks.
- **Adapted / reused upstream components:** GPT-2 backbone and tokenizer via Hugging Face `transformers` (`GPT2LMHeadModel`, `AutoTokenizer`), WikiText-2 Raw via Hugging Face `datasets` (`Salesforce/wikitext`), PyTorch SDPA (`attn_implementation="sdpa"`), and assisted generation for speculative decoding. Multi-token prediction follows Gloeckle et al. (2024); gradient projection is inspired by PCGrad (Yu et al., 2020).
- **AI-assisted development:** AI coding assistants were used to help structure repository scaffolding, audit code/artifacts, write unit tests, and format documentation/LaTeX. All experimental designs, training runs, result verifications, and technical conclusions were executed and verified by the project team.

## License and citation

Code and documentation are released under the MIT License; see LICENSE. WikiText-2 retains its own CC
BY-SA 3.0 / GFDL terms, and GPT-2 retains its upstream terms.

```bibtex
@misc{aie417mtp2026,
  title        = {PERSIST-MTP: Persistence-Aware Selective Gradient Projection for Multi-Token Prediction},
  author       = {{AIE417 Project Team}},
  year         = {2026},
  howpublished = {\url{https://github.com/adhamashraf7788/Multi-Token-Prediction-Speculative-Decoding}},
  note         = {AIE417 MTP Project, Phases 1-2 + bonus}
}
```
