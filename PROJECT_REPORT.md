# Multi-Token Prediction → PERSIST-MTP — Full Project Report

**AIE417/AIE418 Final Project · Selected Topics in AI · December 2026**
**Repository:** `Multi-Token-Prediction-Speculative-Decoding` · **Live demo:** [huggingface.co/spaces/AdhamAshraf/persist-mtp-demo](https://huggingface.co/spaces/AdhamAshraf/persist-mtp-demo)

---

## 1. What this project is (in one paragraph)

We asked whether **multi-token prediction (MTP)** — training a causal LM with auxiliary heads that
predict tokens $+2$ positions ahead — can be made to *work* at small scale (GPT-2 124M, one epoch,
WikiText-2). Phase 1 showed plain MTP **loses** to next-token training (val PPL 25.94 vs 24.53) and
diagnosed why: the auxiliary gradient conflicts with the primary gradient in the late shared layers
(cosine similarity $\approx -0.10$ in the final block). Phase 2 proposed **PERSIST-MTP**, a
persistence-gated, layer-selective gradient projection. The full study ran **8 conditions × up to 3
seeds = 22 training jobs**, plus **two inference-acceleration bonus attempts** (speculative decoding
— slower; fast attention via SDPA — **1.18× faster with zero quality loss**), plus a **live Gradio
three-model comparison** on free ZeroGPU, an IEEE paper, and this report.

---

## 2. Assignment requirements → where they live

| Requirement | Status | Where |
|---|---|---|
| Phase 2: Base NTP / Standard MTP / Improved MTP, matched splits/tokenizer/budget | ✅ | Conditions A / B / H (best recipe), `notebooks/Phase2_PERSIST_MTP_Experiments.ipynb` |
| Val/test loss, PPL, top-1, train time, memory + method-specific metric | ✅ | `reports/Experimental_Results.md`, `results/`, projection-event counts |
| ≥ 2 ablations | ✅ | C (immediate PCGrad), D, E, G, I — five ablations |
| Multi-seed (≥3 seeds) | ✅ | Seeds 42/123/7 for A, B, D, E, G, H, I (19 jobs) + C at seed 42 |
| Method-vs-compute discussion, limitations | ✅ | Paper §6, §7 of this report |
| IEEE 4–6 page paper | ✅ | `reports/paper/MTP_Phase2_Paper.md` + `.pdf` |
| Live demonstration of three-model comparison (4/20 discussion marks) | ✅ | Gradio Space `persist-mtp-demo` (ZeroGPU, free) + static results Space |
| Bonus +5: **exactly ONE** inference-acceleration technique, fair benchmark | ✅ (submitted: **fast attention**) | `notebooks/Bonus_Fast_Attention_SDPA_Benchmark.ipynb`; speculative decoding documented as the alternative attempt |
| Notebook runs standalone on Colab/Kaggle | ✅ | Installs deps, downloads WikiText-2 + GPT-2 at runtime |

---

## 3. Phase 1 recap (archived, published earlier)

**Setup:** GPT-2 124M, WikiText-2 Raw, one epoch, block 256, batch 8, AdamW lr $5\times10^{-5}$.

| | Base NTP (A) | Standard MTP (B) |
|---|---|---|
| Val loss | 3.19997 | 3.25598 |
| Val PPL | **24.53** | 25.94 (+5.76%) |
| Val top-1 | **41.12%** | 40.63% |
| Train time / peak mem | baseline | +20.55% / +34.33% |

**Gradient diagnostic (the seed of Phase 2):** cosine similarity between primary (+1) and
auxiliary (+2) gradients declines with depth — layers 0–7 > 0.33, layer 8 → 0.195, **final block
−0.104 (conflict in 4/5 batches)**. The auxiliary objective fights the primary objective in the
late shared layers → optimisation interference.

---

## 4. The method: PERSIST-MTP (and what it became)

**Monitor.** Per selected shared block $\ell$, track $c_\ell(t)=\cos(g_\ell^p, g_\ell^a)$ in a
FIFO window of $w=50$; a layer is *persistently conflicted* when the window mean stays $<\tau=0$
for $c=3$ consecutive checks.

**Selective projection.** Only then, and only when the current dot product is negative, project the
auxiliary gradient onto the normal plane of the primary:

$$\tilde g_\ell^a = g_\ell^a - \frac{\langle g_\ell^a, g_\ell^p\rangle}{\lVert g_\ell^p\rVert^2}\,g_\ell^p$$

The primary gradient is **never** modified; projection is released when the window recovers.

**Phase 2b additions** (after the first full run showed PERSIST ≈ Standard):

- **G — norm-balanced auxiliary weighting:** replace the fixed aux weight $0.5$ with a balanced
  scheme that scales the auxiliary gradient weight per step by the ratio of global gradient $L_2$
  norms, $\lambda_t = \operatorname{clip}(\lVert g_p \rVert_2 / (\lVert g_a \rVert_2 + \varepsilon),\, 0.05,\, 2.0)$
  (effective mean weight $\approx 0.34$ instead of $0.5$).
- **H — PERSIST + balanced weighting** (the full recipe).
- **I — Adam-aware sign masking** (zero the auxiliary gradient componentwise where it opposes the
  primary in coordinate sign space).

### Final condition set (what actually ran)

| ID | Condition | Seeds | Purpose |
|----|-----------|-------|---------|
| A | Base NTP | 42/123/7 | Lower-cost reference |
| B | Standard MTP | 42/123/7 | Reproduce Phase 1 behaviour |
| C | Immediate PCGrad (every negative batch), final 4 layers | 42 | Naive projection control |
| D | PERSIST-MTP, final 4 layers (the Phase 2 proposal) | 42/123/7 | Primary proposal |
| E | PERSIST-MTP, all 12 shared layers | 42/123/7 | Layer-scope ablation |
| G | Standard MTP + balanced aux weighting | 42/123/7 | Isolate the *weighting* effect |
| H | PERSIST-MTP + balanced aux weighting | 42/123/7 | Full recipe |
| I | Standard MTP + Adam-aware sign masking | 42/123/7 | Alternative-conflict-handling ablation |

*(The originally planned monitor-only F, sensitivity grid, and symmetric-projection conditions were
replaced by G/H/I when the v2 run showed D ≈ B — see §8.)*

### Matched protocol (all conditions)

Same pretrained GPT-2 start, same WikiText-2 splits (9,486/980/1,123 blocks), same tokenizer, one
epoch, batch 8, AdamW (lr $5\times10^{-5}$, wd 0.01), FP32, identical evaluation (token-weighted
loss, PPL = exp(loss), primary-head top-1). 22 jobs ran on **2× Kaggle T4** in two parallel
subprocess workers with per-job HF backup/resume. Differences are attributable to the method only.

---

## 5. Results

### 5.1 Single-seed (seed 42) — all eight conditions

| Condition | Val loss | Val PPL | Val top-1 | Test PPL | Train time | Peak mem | Proj. events |
|---|---|---|---|---|---|---|---|
| A Base NTP | 3.2016 | **24.57** | **0.4114** | **24.19** | 724 s | 5.49 GB | — |
| B Standard MTP | 3.2547 | 25.91 | 0.4064 | 25.51 | 1791 s | 6.85 GB | 0 |
| C Immediate PCGrad | 3.2553 | 25.93 | 0.4057 | 25.52 | 1889 s | 6.85 GB | 4,601 |
| D PERSIST (proposal) | 3.2550 | 25.92 | 0.4056 | 25.51 | 1812 s | 6.85 GB | 4,596 |
| E PERSIST all-layers | 3.2522 | 25.85 | 0.4060 | 25.44 | 1931 s | 8.07 GB | 7,900 |
| G Balanced weights | 3.2340 | 25.38 | 0.4084 | 24.98 | 1698 s | 6.85 GB | 0 |
| **H PERSIST + balanced** | **3.2328** | **25.35** | 0.4082 | **24.95** | 1690 s | 6.85 GB | 4,497 |
| I Sign mask | 3.2723 | 26.37 | 0.4033 | 25.97 | 1672 s | 6.85 GB | 4,740 |

### 5.2 Multi-seed stability (seeds 42/123/7, mean ± sample spread)

| Condition | Val PPL | Test PPL | Val top-1 |
|---|---|---|---|
| A Base NTP | **24.558 ± 0.021** | **24.153 ± 0.025** | **0.4118** |
| B Standard MTP | 25.938 ± 0.027 | 25.540 ± 0.034 | 0.4064 |
| D PERSIST | 25.960 ± 0.031 | 25.559 ± 0.037 | 0.4058 |
| E PERSIST all-layers | 25.889 ± 0.034 | 25.482 ± 0.040 | 0.4061 |
| G Balanced | 25.384 ± 0.011 | 24.984 ± 0.013 | 0.4086 |
| **H PERSIST + balanced** | **25.363 ± 0.009** | **24.959 ± 0.009** | 0.4085 |
| I Sign mask | 26.397 ± 0.022 | 25.990 ± 0.017 | 0.4035 |

### 5.3 Paired per-seed deltas (same seed, minus baseline; negative = better)

| Comparison | Δ val PPL | per-seed | Reading |
|---|---|---|---|
| G − B (weighting effect alone) | **−0.554 ± 0.023** | −0.531, −0.577, −0.554 | dominant effect, all seeds |
| H − G (pure PERSIST at matched weighting) | **−0.021 ± 0.013** | −0.030, −0.027, −0.006 | small but consistent, all seeds |
| H − B (full recipe) | **−0.575 ± 0.025** | −0.561, −0.604, −0.560 | best MTP vs standard |
| E − B (all-layer PERSIST) | **−0.049 ± 0.014** | −0.065, −0.045, −0.037 | consistent small win |
| D − B (proposal as originally specified) | +0.022 ± 0.015 | +0.008, +0.021, +0.038 | neutral (slightly worse) |
| I − B (sign mask) | **+0.460 ± 0.042** | +0.461, +0.418, +0.501 | clearly harmful |
| B − A (standard MTP vs base) | +1.380 ± 0.059 | | the Phase-1 gap reproduces |
| H − A (best MTP vs base) | +0.805 ± 0.034 | | gap nearly halved |

### 5.4 What the results say

1. **The fixed auxiliary weight was the real problem.** Balanced weighting alone buys −0.55 PPL —
   ~45× the seed noise. The balanced scheme's *mean* effective weight is ≈ 0.33–0.34, i.e. the
   fixed $0.5$ was too aggressive; most of "MTP's weakness at small scale" was over-weighting the
   auxiliary objective, not MTP itself.
2. **PERSIST contributes a smaller, consistent gain on top.** H < G at every seed (−0.021 ± 0.013)
   and E < B at every seed (−0.049 ± 0.014). The projection machinery is doing something real, but
   it is a refinement, not the headline.
3. **The original proposal (D) as specified is neutral** (+0.022 ± 0.015 vs B) — an honest
   negative for the exact Phase 2 proposal, fully diagnosed by G/H.
4. **Sign masking (I) actively hurts** (+0.460 ± 0.042) — componentwise zeroing destroys useful
   auxiliary signal faster than it removes conflict.
5. **MTP still does not beat base NTP** (H − A = +0.805) — criterion (2) of the proposal's success
   test fails; the gap is halved (1.38 → 0.80) but not closed. Reported as-is.
6. **Overhead is honest and now well characterised:** MTP costs ≈ 2.4× base-NTP wall time (two
   backward passes + per-head losses) and +1.36 GB peak memory; PERSIST's monitor+projection adds
   no measurable overhead over standard MTP (H 1,700 s vs B 1,828 s mean — within noise), while
   immediate PCGrad (C) and all-layers E are the expensive ones (4,601 / 7,900 projection events;
   E also +1.2 GB for per-layer bookkeeping).

---

## 6. Bonus attempts (both documented; one submitted)

The rubric allows **exactly one** inference-acceleration technique, not MTP and not the Phase 1/2
improvement, with a fair baseline-vs-optimised benchmark (same model/hardware/prompts/decoding:
latency, tokens/s, speedup, memory, quality). We attempted two and **submit fast attention**.

### 6.1 Attempt 1 — Speculative decoding (documented; NOT submitted)

`gpt2` target + `distilgpt2` draft (6 layers, 82M, same tokenizer), Transformers assisted
generation, 15 shared prompts, budgets 32/128, greedy, KV cache on, T4:

| Budget | Baseline (cached) | Speculative | Speedup | Quality |
|---|---|---|---|---|
| 32 tok | 0.320 s · 100.1 tok/s · 0.51 GB | 0.550 s · 58.2 tok/s · 0.87 GB | **0.581×** | 15/15 exact |
| 128 tok | 1.249 s · 102.5 tok/s · 0.52 GB | 1.745 s · 73.4 tok/s · 0.88 GB | **0.716×** | 15/15 exact |

KV-cache control (same notebook): 0.954× / 0.974× — confirms the cached baseline assumption.

**Verdict: a correct but negative result.** Lossless (100% exact match) yet **slower**: at batch-1,
short-prompt, small-model scale, the draft model's forward pass and assisted-generation bookkeeping
cost more than the accepted-prefix savings. Kept as rigorous negative evidence; not the submitted
bonus.

### 6.2 Attempt 2 — Fast attention: SDPA fused kernels vs eager (SUBMITTED)

Same GPT-2 loaded twice (`attn_implementation="eager"` vs `"sdpa"`), **SHA-256 hash-asserted
identical weights**, same 15 prompts, budgets 32/128, greedy + KV cache, strict FP32
(`allow_tf32=False`), CUDA-synchronised timing, median of 3 repeats, alternating run order.
Kernel probe first: on the T4 (SM 7.5) FlashAttention is unavailable; the **memory-efficient fused
kernel is available** (and used). `notebooks/Bonus_Fast_Attention_SDPA_Benchmark.ipynb`.

**Main result (FP32, matched):**

| Budget | Eager | SDPA | Speedup | Throughput | Peak mem | Token agreement |
|---|---|---|---|---|---|---|
| 32 tok | 5.686 s · 84.4 tok/s | 4.794 s · 100.1 tok/s | **1.186×** | +18.6% | 1.771 GB = 1.771 GB | **100%** |
| 128 tok | 22.651 s · 84.8 tok/s | 19.374 s · 99.1 tok/s | **1.169×** | +16.9% | 1.778 GB = 1.778 GB | **100%** |

**Quality:** WikiText-2 val PPL **28.7703 vs 28.7703 (Δ = 0.0000)**; max |Δlogits| = 6.9e-05;
100% greedy token agreement in FP32.

**Context sweep** (attention is $O(L^2)$; gen 64): L=128 → **1.190×**, L=512 → **1.225×**,
L=960 → **1.207×** — the gain holds (and peaks) at long context, with 100% agreement.

**Precision trade-off (matched FP16 both sides):** 1.199× @32 / 1.168× @128 — no extra speedup on
T4, and greedy agreement drops (86.7% / 80.0% exact prompts; 95.2% / 86.0% tokens) because fp16
rounding perturbs near-ties. **We stay in FP32: bit-identical quality for a free ~1.18×.**

**Verdict: correct implementation, measured comparison, working demo, clean trade-off analysis →
this is the submitted bonus.** 1.18× end-to-end on identical weights, zero measured quality loss.

---

## 7. Live demonstration (4/20 discussion marks)

Two Hugging Face Spaces, both created and populated by the notebook:

1. **[AdhamAshraf/persist-mtp-demo](https://huggingface.co/spaces/AdhamAshraf/persist-mtp-demo)** —
   Gradio three-model comparison (Base NTP vs Standard MTP vs PERSIST-MTP) on **free ZeroGPU**
   (`zero-a10g`, no PRO plan): CPU-side model download/prep, inference wrapped in
   `@spaces.GPU(duration=60)`, models returned to CPU and GPU released between calls.
   Cold start ≈ 12.6 s (checkpoint download), warm response ≈ 2.0 s. API calls require the HF
   token (anonymous calls hit the shared ZeroGPU quota).
2. **[AdhamAshraf/persist-mtp-results](https://huggingface.co/spaces/AdhamAshraf/persist-mtp-results)** —
   static `index.html` results page generated from the real run artifacts (tables + figures).

Checkpoints: **[AdhamAshraf/persist-mtp-checkpoints](https://huggingface.co/spaces/AdhamAshraf/persist-mtp-checkpoints)**
(all 22 `v2/checkpoints/*.pt`, `v2/job_results/*.json`, logs, CSVs, figures, both bonus JSONs).

---

## 8. Everything we tried — and everything that went wrong

A chronological, honest log (details matter for reproducibility and for the "unsuccessful attempts
are graded too" clause):

1. **Phase 1 study** — Base vs Standard MTP + gradient diagnostic (archived, published).
2. **First Phase 2 notebook draft (discarded):** the MTP training loop computed both head losses
   from `per_head_cross_entropy([outputs[1]], batch)`, silently training the auxiliary head on the
   *+1* target (k=1). **Fixed** to compute both heads from the full output list; every number from
   the old notebook (`notebookf6f4f35cb9.ipynb`) is discarded and never used.
3. **v2 full run (A–E):** D ≈ B (PERSIST neutral) → triggered the Phase 2b design (G/H/I) instead
   of declaring victory.
4. **Windows clobber incident (twice):** the Downloads copy of the notebook was overwritten by a
   1.9 KB Kaggle starter file mid-delivery; restored from backup, md5-verified end-to-end.
5. **FileNotFoundError in the results-Space cell:** `open("hf_space/index.html")` pointed at the
   old single-Space staging dir after the two-Space split; fixed to `hf_space_results/`, full
   simulation passed.
6. **HF 402 on the demo Space:** `cpu-basic` hardware requires PRO; **ZeroGPU (`zero-a10g`) is
   free** — Space recreated on ZeroGPU with the `@spaces.GPU` pattern; no PRO needed.
7. **Duplicate perplexity heading** in the demo summary — removed.
8. **Phase 2b run hang (8 h):** a transient HF resume-check failure re-queued an already-finished
   job (B); the session's GPU then wedged during model load. Diagnosis: all 22 jobs were already
   complete and uploaded (verified file-by-file on HF); the run was interrupted — no data lost.
   Root cause of the re-queue: the small result-JSON download failed once at startup while the
   checkpoint-existence check returned "unsure" → trusted JSON missing → job re-ran.
9. **Fast-attention notebook bugs (found and fixed before the recorded run):**
   - `load_dataset("wikitext", …)` — legacy bare repo id rejected by current `huggingface_hub`
     (`HfUriError`); the main notebook's `Salesforce/wikitext` form is the correct one.
   - `make_context()` returned a raw tensor while the harness did `**enc` / `enc.input_ids`
     (`TypeError: argument after ** must be a mapping`); harness now reads `enc["input_ids"]`
     (valid for both BatchEncoding and dicts) and the context builder returns a mapping.
10. **Two bonus attempts** — speculative decoding measured honestly as a *slowdown* (0.59×/0.72×),
    fast attention as the win (1.18×, lossless) → submit fast attention, keep both in the report.

**Incidents 4–9 each cost a session but zero data**, because every job/result/figure is
auto-backed-up to HF after completion (that is also how the hung run's work was recovered).

---

## 9. Artifacts

| Artifact | Location |
|---|---|
| Phase 2 notebook (all 22 jobs, ablations, multi-seed, both bonus cells, Space creation) | `notebooks/Phase2_PERSIST_MTP_Experiments.ipynb` |
| Fast-attention bonus notebook (submitted bonus) | `notebooks/Bonus_Fast_Attention_SDPA_Benchmark.ipynb` |
| IEEE paper (4–6 pp) | `reports/paper/MTP_Phase2_Paper.md` + `.pdf` |
| This report | `PROJECT_REPORT.md` + `PROJECT_REPORT.pdf` |
| Result tables / figures | `reports/Experimental_Results.md`, `results/`, `phase2_*summary.csv` |
| Reproducibility guide | `reports/Reproducibility.md` |
| Gradio demo app + static results page | `hf_space/app.py`, `hf_space_results/index.html` |
| Raw results (22 jobs) + both bonus JSONs | HF `AdhamAshraf/persist-mtp-checkpoints` (`v2/`, `phase2_bonus_*.json`) |
| Checkpoints (22) | HF `AdhamAshraf/persist-mtp-checkpoints/v2/checkpoints/` |

---

## 10. Conclusions and lessons

1. **Diagnosis beats intervention.** Phase 1's gradient diagnostic pointed at late-layer conflict;
   the ablation programme then showed the *dominant* lever was loss weighting, not projection —
   which the diagnostic alone could not reveal. Both halves were needed.
2. **Negative results, reported properly, are findings.** D neutral, I harmful, speculative
   decoding slower — each is measured under matched protocol with seeds/controls, and each is
   diagnosed, not just recorded.
3. **The submitted improvement:** PERSIST + balanced weighting (H) = **25.363 ± 0.009** val PPL vs
   standard MTP **25.938 ± 0.027** (−0.575 paired, all seeds), with no measurable overhead over
   standard MTP — while honestly still 0.8 PPL behind base NTP.
4. **The submitted bonus:** fast attention (SDPA vs eager) = **1.18× end-to-end, bit-identical
   greedy outputs, PPL delta 0.0000** on the same GPU — a clean, fair, reproducible +5.
5. **Infrastructure lessons:** hash-assert matched weights before benchmarking; probe kernels
   instead of assuming; back up every job to the Hub immediately; pin dataset ids in namespace
   form; never trust a resume-check you cannot verify.

---

*Report generated December 2026 as part of the AIE417/AIE418 final project deliverables.
All numbers in this report come from the archived run artifacts (`v2/job_results/*.json`,
`phase2_multiseed_summary.csv`, `phase2_bonus_inference.json`,
`phase2_bonus_fast_attention.json`).*
