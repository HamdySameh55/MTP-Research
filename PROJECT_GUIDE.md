# PERSIST-MTP: Complete Project Guide & Technical Walkthrough

**Course:** Selected Topics in AI (AIE417 / AIE418) · **Final Project (Phases 1 + 2 + Bonus)**  
**Team:** AIE417 MTP Research Team · **Date:** December 2026

---

## 1. Executive Summary — The Project in 60 Seconds

Standard language models are trained with **Next-Token Prediction (NTP)**: given tokens $x_1, \dots, x_t$, predict $x_{t+1}$. **Multi-Token Prediction (MTP)** attaches extra prediction heads to the same Transformer backbone so the model simultaneously learns to predict tokens further ahead ($x_{t+1}, x_{t+2}, \dots$).

In **Phase 1**, we built a controlled benchmark comparing **Base NTP** against **Standard 2-head MTP** on GPT-2 (124M) fine-tuned for 1 epoch on WikiText-2 Raw. Standard MTP performed **worse** than Base NTP (validation perplexity `25.94` vs. `24.53`) while costing more time and VRAM. A per-layer gradient diagnostic revealed why: in the final Transformer blocks, the `+1` (primary) and `+2` (auxiliary) gradients pointed in **opposite directions** (negative cosine similarity in block 11).

In **Phase 2**, we designed, implemented, and tested **PERSIST-MTP** (persistence-aware selective gradient projection) plus a comprehensive **8-condition × 3-seed ablation study (22 trained checkpoints)** to isolate both *directional conflict* and *gradient magnitude imbalance*:

> **Main Phase 2 Finding:** Standard MTP's degradation at small scale comes primarily from **over-weighting the auxiliary gradient** (fixed $\lambda = 0.5$) combined with **persistent late-layer directional conflict**. Adding **norm-balanced auxiliary weighting + PERSIST projection (Condition H)** cuts validation perplexity from **`25.938 ± 0.027`** to **`25.363 ± 0.009`** (and test perplexity from **`25.540`** to **`24.959`**, a consistent **−0.575 PPL** win across all 3 seeds), cutting the gap to Base NTP (`24.558`) nearly in half without extra inference parameters.

For the **+5 Bonus (Alternative Inference Optimization)**, we benchmarked two non-MTP techniques under identical hardware and prompts:
1. **Speculative Decoding** (`gpt2` + `distilgpt2`): lossless (`15/15` exact match) but slower (`0.581×–0.716×`) at 124M scale — documented honestly as a negative result.
2. **Fast Attention — PyTorch SDPA Fused Kernels vs. Eager (Submitted Bonus):** on SHA-256-identical GPT-2 weights, delivers a **1.186× (32 tok) / 1.169× (128 tok) end-to-end speedup** (up to **1.225×** at 512 context) with **0.0000 perplexity difference** and **100% greedy token agreement**.

---

## 2. How the Three Models Work

All models share the exact same **pretrained GPT-2 (124M)** backbone (12 Transformer blocks, 768 hidden size, 12 attention heads, 50,257 vocab) and tied token-embedding / LM-head matrix.

```text
Input tokens x [B, T]
        │
        ▼
┌───────────────────────────────────────────────────────┐
│   Shared GPT-2 Backbone (12 Transformer blocks h₀–h₁₁)│
│   Output hidden states: h ∈ R^(B × T × 768)           │
└───────────────────────────┬───────────────────────────┘
                            │
             ┌──────────────┴──────────────┐
             ▼                             ▼
       lm_head(h)                   ResidualHead(h)
      (Offset +1)               h' = h + GELU(W₂h + b₂)
             │                       (zero-initialized)
             ▼                             │
      Logits Head 1                        ▼
     Predicts x_{t+1}                 lm_head(h')
                                      (Offset +2)
                                           │
                                           ▼
                                    Logits Head 2
                                   Predicts x_{t+2}
```

### Model 1 — Base NTP (Condition A)
- Standard causal LM (`models/base_ntp.py`). Uses only Head 1 (`lm_head(h)`) with shifted cross-entropy loss.
- **Unique parameters:** `124,439,808`.

### Model 2 — Standard MTP (Condition B)
- Adds one zero-initialized `ResidualHead` (`768 × 768 + 768 = 590,592` extra parameters, `+0.47%`) for offset `+2` (`models/mtp_model.py`).
- Because `W₂` and `b₂` start at `0`, `h' == h` at step 0, so the auxiliary head starts smoothly from the pretrained representation.
- Trained with fixed weighted loss: $\mathcal{L} = 1.0\,\mathcal{L}_{+1} + 0.5\,\mathcal{L}_{+2}$.
- Evaluated strictly on **Head 1** (next-token prediction) for a fair apples-to-apples comparison with Base NTP.

### Model 3 — Improved MTP: PERSIST-MTP + Norm-Balanced Weighting (Condition H)
PERSIST-MTP (`models/gradient_monitor.py`, `models/projection.py`, `training/persist_mtp.py`) fixes **two** failure modes of Standard MTP during training (with **zero** extra inference cost):

**Step 1 — Detection (Rolling-Window Cosine Monitor):**
For each monitored Transformer block $\ell \in \{8, 9, 10, 11\}$, we compute the cosine similarity between the primary gradient $g_\ell^p = \nabla_{\theta_\ell}\mathcal{L}_{+1}$ and auxiliary gradient $g_\ell^a = \nabla_{\theta_\ell}\mathcal{L}_{+2}$:

$$c_\ell(t) = \frac{\langle g_\ell^p, g_\ell^a \rangle}{\|g_\ell^p\|_2 \, \|g_\ell^a\|_2 + \varepsilon}$$

A layer is flagged as **persistently conflicted** only when the mean of its last $w = 50$ cosine values stays below $\tau = 0.0$ for $c = 3$ consecutive checks. This avoids reacting to single-batch noise.

**Step 2 — Intervention (Asymmetric Selective Projection):**
When a layer is persistently conflicted *and* $\langle g_\ell^a, g_\ell^p \rangle < 0$, we project only the auxiliary gradient onto the normal plane of the primary gradient:

$$\tilde{g}_\ell^a = g_\ell^a - \frac{\langle g_\ell^a, g_\ell^p \rangle}{\|g_\ell^p\|_2^2}\, g_\ell^p$$

The primary gradient $g_\ell^p$ is **never** modified or down-weighted.

**Step 3 — Norm-Balanced Auxiliary Weighting (Phase 2b breakthrough):**
The `+2` token is harder to predict than `+1` (loss ~5.3 vs. ~3.0), so its raw gradient norm is much larger. Instead of a fixed $\lambda = 0.5$, we dynamically scale the auxiliary weight each step so the two tasks have balanced global gradient norms:

$$\lambda_t = \operatorname{clip}\!\left(\frac{\|g_p\|_2}{\|g_a\|_2 + \varepsilon},\; 0.05,\; 2.0\right)$$

In practice, $\lambda_t$ settles around **0.32–0.34**, preventing the harder `+2` objective from overwhelming the shared trunk.

---

## 3. Experimental Setup & Full Results

### Controlled Protocol (Identical Across All 22 Runs)
- **Dataset:** WikiText-2 Raw (`Salesforce/wikitext`, `wikitext-2-raw-v1`), block size `256` (`9,486` train / `980` val / `1,123` test blocks).
- **Training Budget:** 1 epoch (`1,185` steps at batch size `8`), AdamW (`lr = 5e-5`, `wd = 0.01`), FP32, fresh pretrained GPT-2 start.
- **Multi-Seed Stability:** Seeds **`42`, `123`, `7`** across 7 conditions + seed `42` for Condition `C` = **22 full runs** on Kaggle 2× T4 GPUs.

**Table 1. Multi-Seed Comparison Across All Conditions (Seeds 42, 123, 7; Lower PPL is Better).**

| ID | Condition | Val PPL (mean ± std) | Test PPL (mean ± std) | Val Top-1 | Test Top-1 | Mean Train Time |
|---|---|---:|---:|---:|---:|---:|
| **A** | **Base NTP (Baseline)** | **24.558 ± 0.021** | **24.153 ± 0.025** | **41.18%** | **41.55%** | 737 s |
| **B** | Standard MTP (fixed λ = 0.5) | 25.938 ± 0.027 | 25.540 ± 0.034 | 40.64% | 41.02% | 1,828 s |
| **C** | Immediate PCGrad (seed 42) | 25.930 | 25.520 | 40.57% | 41.00% | 1,889 s |
| **D** | PERSIST-MTP (layers 8–11, fixed λ) | 25.960 ± 0.031 | 25.559 ± 0.037 | 40.58% | 40.96% | 1,840 s |
| **E** | PERSIST-MTP (all 12 layers, fixed λ) | 25.889 ± 0.034 | 25.482 ± 0.040 | 40.61% | 40.98% | 1,785 s |
| **G** | Standard MTP + Balanced λ | 25.384 ± 0.011 | 24.984 ± 0.013 | 40.86% | 41.23% | 1,696 s |
| **H** | **PERSIST-MTP + Balanced λ (Best)** | **25.363 ± 0.009** | **24.959 ± 0.009** | **40.85%** | **41.21%** | 1,701 s |
| **I** | Adam-Aware Sign Masking (Neg. Control) | 26.397 ± 0.022 | 25.990 ± 0.017 | 40.35% | 40.71% | 1,677 s |

![Phase 2 multi-condition comparison](reports/figures/phase2_comparison.png)
*Figure 1. Perplexity, accuracy, and training cost comparison across all Phase 2 conditions.*

### What Each Ablation Proves
- **G − B = −0.554 ± 0.023 PPL:** Gradient-norm balancing is the **dominant lever**. Fixed `0.5` was over-weighting the noisier `+2` gradient.
- **H − G = −0.021 ± 0.013 PPL (all 3 seeds):** Adding persistence-gated projection on top of balanced weighting gives a **small, consistent refinement** with the tightest variance of any MTP run (`±0.009`).
- **E − B = −0.049 ± 0.014 PPL:** Extending PERSIST to all 12 layers helps slightly under fixed weighting, at `+1.22 GB` extra VRAM.
- **D − B = +0.022 ± 0.015 PPL:** Directional projection *alone* under fixed `λ = 0.5` is neutral — proving direction without magnitude control is insufficient.
- **I − B = +0.460 ± 0.042 PPL:** Hard coordinate-wise sign masking deletes ~44% of auxiliary updates and actively hurts quality.
- **H − A = +0.805 ± 0.034 PPL:** Even our best MTP recipe still trails Base NTP at 124M / 1-epoch scale, consistent with Gloeckle et al. (2024) who found MTP benefits emerge at multi-billion parameter scale.

![Per-layer gradient conflict diagnostics](reports/figures/phase2_conflict_diagnostics.png)
*Figure 2. Layer-wise gradient cosine similarity and conflict rates. In Standard MTP, block 11 has mean cosine −0.6636 (negative on 1,185/1,185 steps); Condition H reduces conflict to −0.4908.*

---

## 4. Bonus (+5 Marks): Alternative LLM Inference Optimization

We tested **two** inference-acceleration techniques completely independent of MTP on the same GPT-2 model, same 15 prompts, greedy decoding, KV cache enabled, and Tesla T4 GPU:

**Table 2. Bonus Inference Benchmarks (T4 GPU, 15 Prompts, Greedy + KV Cache).**

| Technique | Status | Budget | Baseline | Optimized | Speedup | Peak Mem | Quality / Parity |
|---|---|---|---:|---:|---:|---:|---|
| **Fast Attention (SDPA vs. Eager)** | **Submitted** | 32 tok | 5.686 s · 84.4 tok/s | 4.794 s · 100.1 tok/s | **1.186×** | 1.771 = 1.771 GB | **100% exact, ΔPPL = 0.0000** |
| **Fast Attention (SDPA vs. Eager)** | **Submitted** | 128 tok | 22.651 s · 84.8 tok/s | 19.374 s · 99.1 tok/s | **1.169×** | 1.778 = 1.778 GB | **100% exact, ΔPPL = 0.0000** |
| **Fast Attention (Context Sweep)** | **Submitted** | L = 512 / 960 | 3.978 s / 4.107 s | 3.248 s / 3.403 s | **1.225× / 1.207×** | 1.85 / 1.91 GB | **100% exact token match** |
| Speculative (`gpt2` + `distilgpt2`) | Documented Neg. | 32 / 128 tok | 0.320 s / 1.249 s | 0.550 s / 1.745 s | **0.581× / 0.716×** | 0.52 → 0.88 GB | 15/15 exact match (lossless) |

### Why Fast Attention Wins & Speculative Decoding Loses at 124M Scale
- **Speculative Decoding loses** because `distilgpt2` (82M) is only `1.5×` smaller than `gpt2` (124M). At batch size 1, drafting + verification overhead costs more than the accepted tokens save.
- **Fast Attention (SDPA) wins** because PyTorch's fused memory-efficient kernel (T4, SM 7.5) avoids materializing the full $L \times L$ attention score matrix in HBM. In FP32, we verify identical SHA-256 weights (`dba84d2c...`), `max |Δlogits| = 6.9e-5`, `ΔPPL = 0.0000`, and `100%` token agreement. (We also tested matched FP16 and found token agreement dropped to `86.0%` due to rounding near argmax ties, proving FP32 is the lossless operating point.)

---

## 5. Repository Structure & How to Run Everything

```text
MTP/
├── README.md                          # Project overview, tables, attribution disclosure
├── PROJECT_GUIDE.md / .pdf            # This complete explanation & defense guide
├── PROJECT_REPORT.md / .pdf           # Chronological engineering log & incident report
├── configs/                           # YAML configs for Base, Standard MTP, and C/D/E/G/H/I
├── models/
│   ├── base_ntp.py                    # Base NTP GPT-2 wrapper
│   ├── mtp_model.py                   # GPT2MTP with zero-initialized ResidualHead
│   ├── objectives.py                  # Shifted target builder & weighted MTP loss
│   ├── gradient_monitor.py            # Rolling-window cosine conflict monitor
│   └── projection.py                  # Selective projection & sign-masking functions
├── training/
│   ├── common.py                      # Shared seeding, optimizer, logging, loop helpers
│   ├── train_base.py                  # Base NTP CLI trainer
│   ├── train_mtp.py                   # Standard MTP CLI trainer
│   └── persist_mtp.py                 # Unified Phase 2 CLI trainer (C/D/E/G/H/I)
├── evaluation/                        # Token-weighted metrics & gradient diagnostics
├── tests/                             # Fast CPU unit tests (objectives, models, monitor, projection)
├── notebooks/
│   ├── SELECTED_original.ipynb                    # Archived Phase 1 notebook (SHA-256 verified)
│   ├── Phase2_PERSIST_MTP_Experiments.ipynb       # Full 22-job Phase 2 study + spec bonus
│   └── Bonus_Fast_Attention_SDPA_Benchmark.ipynb  # Submitted Fast Attention SDPA bonus
├── results/                           # Phase 1 + Phase 2 CSV/JSON results & bonus JSONs
├── reports/
│   ├── figures/                       # Phase 1 + Phase 2 comparison & conflict plots
│   └── paper/MTP_Phase2_Paper.md/.pdf # IEEE two-column final research paper
├── hf_space/app.py                    # Live Gradio demo (3-model comparison + Fast Attention tab)
└── scripts/build_phase2_docs.py       # Rebuilds IEEE Phase 2 PDF & Project Guide PDF
```

### Quick Commands
- **Run unit tests (CPU, no downloads):** `pytest -q`
- **Train winning Condition H locally:** `python -m training.persist_mtp --config configs/persist_mtp_balanced_H.yaml`
- **Rebuild PDFs:** `python3 scripts/build_phase2_docs.py`
- **Live Demo (ZeroGPU):** `https://huggingface.co/spaces/AdhamAshraf/persist-mtp-demo`
- **Checkpoints & Raw Logs (22 models):** `https://huggingface.co/AdhamAshraf/persist-mtp-checkpoints`

---

## 6. Discussion 2 Defense Cheat Sheet (Top Examiner Q&A)

1. **Q: Why did you choose PERSIST-MTP instead of plain PCGrad, CAGrad, or GradNorm?**
   *A:* Plain PCGrad projects on every single negative batch (noisy and expensive, and Condition `C` showed `25.93` vs `25.91`). CAGrad alters *both* tasks to find a compromise direction, which can hurt the primary `+1` head. PERSIST-MTP is asymmetric (never touches the primary gradient), layer-selective (only late blocks 8–11 where conflict occurs), and persistence-gated (only intervenes after sustained negative cosine over a 50-step window).
2. **Q: Why did Condition D (original proposal) not beat Standard MTP, while Condition H did?**
   *A:* Our ablations (`G` vs `B`, `H` vs `G`) proved that the `+2` loss (~5.3) produces much larger gradient norms than the `+1` loss (~3.0). At fixed $\lambda = 0.5$, the auxiliary task still overwhelmed the primary head even after removing directional conflict. Norm-balancing (`G`) lowered the effective weight to ~0.34 (`−0.554` PPL), and PERSIST projection (`H`) added a consistent extra `−0.021` PPL gain across every seed.
3. **Q: Why does Improved MTP (`24.96` test PPL) still lose to Base NTP (`24.15`)?**
   *A:* Consistent with Gloeckle et al. (2024), MTP's representational benefits emerge at multi-billion parameter scale (≥3B) and long training horizons. At 124M parameters and 1 epoch, the auxiliary head competes for limited final-layer capacity. Our method halves the degradation (`1.39` → `0.81` PPL) cleanly and reproducibly.
4. **Q: How do you know the improvement isn't from extra parameters or more compute?**
   *A:* Conditions `B`, `C`, `D`, `E`, `G`, `H`, and `I` all have the **exact same architecture and parameter count** (`125,030,400`), the exact same 1-epoch step budget (`1,185` steps), identical data order per seed, and identical primary-head evaluation. Condition `H` even runs slightly faster (`1,701 s`) than Standard MTP (`1,828 s`) in wall-clock mean.
5. **Q: Why did Speculative Decoding get `< 1×` speedup while Fast Attention got `1.18×`?**
   *A:* Speculative decoding pays a draft-model forward pass (`distilgpt2`, 82M) on every step; when the target is only `1.5×` larger (`gpt2`, 124M) at batch 1, drafting costs more than verification saves. Fast Attention (SDPA) speeds up the target model's *own* attention kernel directly by fusing QKᵀ/softmax/V without materializing the $L \times L$ matrix, giving a free `1.17×–1.23×` speedup with `0.0000` PPL loss.
