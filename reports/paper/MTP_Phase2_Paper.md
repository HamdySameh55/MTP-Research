# PERSIST-MTP: Persistence-Aware Selective Gradient Projection for Multi-Token Prediction

**AIE417 • MTP Model Improvement Project • Phase 2**  
**Course:** Selected Topics in AI (AIE417/AIE418)  
**Date:** December 2026

---

## Abstract

Multi-token prediction (MTP) augments a causal language model with auxiliary heads that predict
tokens beyond the immediate next position. In a controlled Phase 1 study on WikiText-2 with a
124M-parameter GPT-2 model, standard two-head MTP underperformed a next-token prediction (NTP)
baseline on validation and test perplexity while increasing training time (+20.55%) and peak GPU
memory (+34.33%). An exploratory Phase 1 gradient diagnostic showed that primary (+1) and auxiliary
(+2) gradients become poorly aligned—and negatively aligned in the final Transformer block—suggesting
optimisation interference in late shared layers.

We propose **PERSIST-MTP**, a persistence-aware, selective gradient-projection extension to standard
MTP. Rather than projecting gradients on every negatively-aligned batch (as in PCGrad), PERSIST-MTP
separates detection from intervention: a rolling-window cosine monitor flags a shared layer as
*persistently conflicted* only when its mean primary–auxiliary cosine similarity stays below a
threshold for several consecutive checks; projection of the auxiliary gradient onto the normal plane
of the primary gradient is then applied only in those layers. The primary gradient is never modified.

We evaluate eight conditions under a matched one-epoch WikiText-2 budget—Base NTP, standard MTP,
PERSIST-MTP (late-layer and all-layer), immediate PCGrad, norm-balanced auxiliary weighting,
PERSIST + balanced weighting, and Adam-aware sign masking—with a 3-seed stability check (19 of 22
jobs multi-seed). The headline finding is that **auxiliary-loss weighting dominates**: balancing
alone improves validation perplexity by $-0.554 \pm 0.023$ over standard MTP, while PERSIST adds a
smaller but consistent further gain ($-0.021 \pm 0.013$ at matched weighting, $-0.049 \pm 0.014$
all-layer), the originally proposed fixed-weight PERSIST is neutral ($+0.022 \pm 0.015$), and sign
masking is harmful ($+0.460 \pm 0.042$). The best recipe reaches $25.363 \pm 0.009$ validation
perplexity vs.\ $25.938 \pm 0.027$ for standard MTP, halving—but not closing—the gap to Base NTP
($24.558 \pm 0.021$). We also report an inference-acceleration bonus study with **two** attempted
techniques under a fair matched benchmark: speculative decoding is lossless but *slower* at this
scale ($0.59\times$–$0.72\times$), whereas **fast attention** (PyTorch SDPA fused kernels vs.\
eager attention on identical, hash-verified weights) delivers **$1.18\times$ end-to-end speedup
with zero measured quality loss** and is the submitted bonus. Negative results are reported with
the same rigour as positive ones, per the project guidelines.

**Index terms:** multi-token prediction, gradient conflict, gradient projection, PCGrad, GPT-2,
WikiText-2, reproducibility.

---

## 1. Introduction

Standard next-token prediction (NTP) trains a causal language model to predict the token immediately
following each position. Multi-token prediction (MTP) [4] extends this by attaching $k$ auxiliary
prediction heads to a shared Transformer trunk, with head $i$ predicting the token $i$ positions ahead.
MTP has been reported to improve sample efficiency and downstream performance at large scale, with
little training-time overhead because the auxiliary heads are used only during training.

Whether these benefits survive at small scale, short context, and a single training epoch is an open
question. Phase 1 of this project [1] compared a GPT-2 NTP baseline with a two-head standard MTP model
on WikiText-2 Raw under a matched budget (one epoch, block size 256, batch size 8, AdamW, lr $5\times
10^{-5}$). The baseline won on every quality metric: validation loss 3.199965 vs. 3.255976 (+1.75%),
validation perplexity 24.53 vs. 25.94 (+5.76%), top-1 accuracy 41.12% vs. 40.63% (−0.49 pp). MTP also
cost 20.55% more training time and 34.33% more peak GPU memory for only 0.47% more parameters.

An exploratory Phase 1 gradient diagnostic computed, per Transformer block, the cosine similarity
between the primary (+1) and auxiliary (+2) gradients. Alignment declined monotonically with depth:
layers 0–7 were above 0.33, layer 8 fell to 0.195, and the final block averaged −0.104, with conflict
in 4 of 5 checked batches [1]. This pattern is consistent with optimisation interference: the auxiliary
objective repeatedly pushes the shared late-layer representations in a direction opposed to the
primary next-token objective.

A naive response is PCGrad-style projection [6] on every batch where the cosine similarity is
negative. That approach has three drawbacks: (1) a single negative batch may be noise; (2)
per-step, per-layer projection adds compute and bookkeeping; (3) repeatedly removing the auxiliary
gradient can discard a globally useful signal. PERSIST-MTP addresses these by gating projection on
*persistent* conflict detected over a rolling window, applied selectively to a small set of late
shared layers.

## 2. Related Work

**Multi-token prediction.** Gloeckle et al. [4] train $n$ independent output heads on a shared trunk
to predict the next $n$ tokens, reporting improved sample efficiency with no training-time overhead
because heads are training-only. Our implementation is a two-head instantiation matching Phase 1:
head 1 is the original language-model head (offset $+1$); head 2 is a zero-initialised residual head
(offset $+2$) reusing the tied language-model projection.

**Gradient conflict in multi-task learning.** When losses share parameters, their gradients may point
in incompatible directions. PCGrad [6] projects a task gradient onto the normal plane of another task
gradient when their dot product is negative. CAGrad [7] seeks a conflict-averse compromise direction.
GradNorm [8] adaptively balances loss magnitudes by gradient norms. PERSIST-MTP is asymmetric
(auxiliary gradient only), layer-selective, and persistence-gated; it is neither CAGrad nor GradNorm,
and differs from PCGrad by projecting only after sustained conflict and releasing projection when
alignment recovers.

**Speculative decoding (bonus attempt 1).** Speculative decoding [9], [12] accelerates autoregressive
inference without changing the output distribution: a small draft model proposes $k$ tokens, and the
target model verifies all of them in a single forward pass, accepting the longest prefix that agrees
with its own (greedy) prediction. Under greedy decoding the procedure is lossless. It is orthogonal
to MTP and to PERSIST-MTP, which makes it a clean inference-acceleration candidate.

**Fast attention (bonus attempt 2, submitted).** Standard (eager) attention materialises the full
$L \times L$ score matrix; PyTorch's Scaled Dot Product Attention (SDPA) dispatches to fused
kernels—FlashAttention [14] on SM 8.0+, a memory-efficient kernel on Turing (SM 7.5), or a math
fallback—avoiding the materialised matrix. Like speculative decoding it is orthogonal to MTP, and
unlike it, SDPA changes only *how* attention is computed, not *what* is computed, so any output
difference is pure floating-point rounding, measurable as logit divergence and token agreement.

## 3. Method

### 3.1 Base NTP and standard MTP (conditions A and B)

Base NTP is a GPT-2 causal language model fine-tuned with the standard shifted cross-entropy loss.
Standard MTP shares one GPT-2 backbone; head 1 (original LM head) predicts offset $+1$, and head 2
applies a zero-initialised residual projection $\tilde{h} = h + \operatorname{GELU}(Wh+b)$ followed by
the tied LM head to predict offset $+2$. The objective is $1.0\,\mathcal{L}_1 + 0.5\,\mathcal{L}_2$.
Both models start from the same pretrained GPT-2 weights and use identical data, optimiser, batch
size, and one-epoch budget.

### 3.2 PERSIST-MTP (Improved MTP, condition D)

PERSIST-MTP adds a training-time monitor and intervention to standard MTP (Section 3.2 of the Phase 2
proposal [2]).

**Monitor.** For each selected shared Transformer block $\ell$, compute the cosine similarity between
the primary-head gradient $g_\ell^p$ and auxiliary-head gradient $g_\ell^a$:

$$c_\ell(t) = \frac{\langle g_\ell^p, g_\ell^a\rangle}{\lVert g_\ell^p\rVert_2\,\lVert g_\ell^a\rVert_2 + \varepsilon}.$$

Maintain a FIFO window of the last $w$ values with mean $\mu_\ell(t)$. A layer is *persistently
conflicted* when $\mu_\ell(t) < \tau$ for $c$ consecutive checks.

**Selective projection.** When a layer is persistently conflicted and the current dot product is
negative, project the auxiliary gradient onto the normal plane of the primary gradient:

$$\tilde{g}_\ell^a = g_\ell^a - \frac{\langle g_\ell^a, g_\ell^p\rangle}{\lVert g_\ell^p\rVert_2^2}\,g_\ell^p
\quad\text{if }\langle g_\ell^a, g_\ell^p\rangle < 0.$$

The combined gradient is $g_\ell^p + \lambda\,\tilde{g}_\ell^a$. Non-conflicted layers and early layers
keep the ordinary combined gradient. Projection is released when the window mean rises above $\tau$.
The primary gradient is never projected or down-weighted.

Initial hyperparameters (proposal Section 4): selected layers = final 4 blocks (8–11), window $w=50$,
consecutive checks $c=3$, threshold $\tau=0.0$, auxiliary weight $\lambda=0.5$.

Two backward passes per step capture per-layer primary and auxiliary gradients on the shared blocks;
a full combined backward then populates all gradients, after which selected-block gradients are
overwritten with the (possibly projected) combined values.

### 3.3 Ablations

| ID | Condition | Seeds | Purpose |
|----|-----------|-------|---------|
| A | Base NTP | 42/123/7 | Lower-cost reference |
| B | Standard MTP | 42/123/7 | Reproduce Phase 1 behaviour |
| C | Immediate PCGrad, final 4 layers | 42 | Naive control: project whenever dot $<0$ |
| D | PERSIST-MTP, final 4 layers | 42/123/7 | Primary proposal (fixed weight 0.5) |
| E | PERSIST-MTP, all 12 shared layers | 42/123/7 | Layer-scope ablation |
| G | Standard MTP + norm-balanced aux weighting | 42/123/7 | Isolate the weighting effect |
| H | PERSIST-MTP + norm-balanced aux weighting | 42/123/7 | Full recipe |
| I | Standard MTP + Adam-aware sign masking | 42/123/7 | Alternative conflict-handling ablation |

Conditions A–E were fixed by the Phase 2 proposal; G/H/I were added after the first full run
showed PERSIST (D) $\approx$ standard MTP (B), replacing the originally planned monitor-only,
sensitivity-grid, and symmetric-projection follow-ups. The norm-balanced scheme rescales the
auxiliary gradient weight per step by the ratio of global gradient $L_2$ norms,
$\lambda_t = \operatorname{clip}(\lVert g_p \rVert_2 / (\lVert g_a \rVert_2 + \varepsilon),\, 0.05,\, 2.0)$
(mean effective weight $\approx 0.34$ instead of the fixed $0.5$); sign masking zeroes
auxiliary-gradient components that oppose the primary gradient in coordinate sign space.

### 3.4 Bonus: inference-acceleration comparison (two attempts; fast attention submitted)

As a bonus (+5 marks) we benchmark inference-acceleration techniques that are distinct from MTP and
from PERSIST-MTP, against standard autoregressive greedy decoding on the **same GPT-2 target model,
the same 15 prompts, the same generation budgets (32/128 new tokens), and the same hardware**, with
CUDA-synchronised timing, warm-up, and the median of three repeats. Metrics for both: end-to-end
latency, throughput (tokens/s), measured speedup, peak GPU memory, and output quality.

**Attempt 1 — speculative decoding [9], [12].** A distilled 6-layer draft (`distilgpt2`, 82M, same
tokenizer) proposes tokens; the 124M target verifies each draft in one forward pass (Transformers
assisted generation). Greedy speculative decoding is lossless, so quality is exact-token agreement
(expected 100%). A KV-cache control (cached vs.\ uncached baseline) is included as a
fair-baseline sanity check, not as a second technique.

**Attempt 2 — fast attention (submitted).** The identical GPT-2 checkpoint is loaded twice,
`attn_implementation="eager"` (baseline) vs.\ `"sdpa"` (optimised), with a SHA-256 state-dict hash
**asserted equal** before any timing. A kernel-availability probe runs first (FlashAttention needs
SM 8.0+; on the study's T4, SM 7.5, the memory-efficient fused kernel is used). Quality is measured
three ways: WikiText-2 validation perplexity parity, max $|\Delta\text{logits}|$, and generated-token
agreement; a context-length sweep (128/512/960 tokens) probes the $O(L^2)$ regime, and a matched
FP16 comparison (both sides) documents the precision trade-off. Implementation: `notebooks/Bonus_Fast_Attention_SDPA_Benchmark.ipynb`.

## 4. Experimental Setup

| Item | Setting |
|------|---------|
| Dataset | WikiText-2 Raw (`Salesforce/wikitext`, `wikitext-2-raw-v1`) |
| Tokenizer | GPT-2 byte-pair tokenizer |
| Base model | Pretrained GPT-2 (124M, 12 layers, 768 hidden, 12 heads) |
| Block size | 256 tokens |
| Train / val / test blocks | 9,486 / 980 / 1,123 |
| Batch size | 8 |
| Optimiser | AdamW, lr $5\times10^{-5}$, wd 0.01, betas (0.9, 0.999), eps $10^{-8}$ |
| Epochs | 1 |
| Precision | FP32 (no mixed precision) |
| MTP heads | 2 (offsets $+1$, $+2$), weights [1.0, 0.5] |
| Evaluation | Token-weighted loss, PPL = exp(loss), top-1 accuracy, primary head |
| Seeds | 42 (single), [42, 123, 7] (multi-seed stability) |
| Hardware | Free Colab/Kaggle T4 GPU (CUDA); CPU fallback for tests |

All three models use identical data splits, tokenizer, starting-point policy (fresh pretrained GPT-2),
evaluation script, and training budget, so differences are attributable to the method rather than to
extra parameters, compute, or undisclosed budgets.

## 5. Results

All numbers below are the matched Phase 2 runs (same session, same 2× T4 hardware, same
protocol); Phase 1 values are kept only as the archived reference. Full per-condition results,
per-head losses, and conflict diagnostics are in the repository (`results/`,
`phase2_results_summary.csv`, `phase2_multiseed_summary.csv`) and in the notebook.

**Table 1. Primary comparison (seed 42): Base NTP vs. Standard MTP vs. PERSIST-MTP (proposal D).**

| Model | Val loss | Val PPL | Val top-1 | Test loss | Test PPL | Test top-1 | Train time | Peak mem. |
|-------|----------|---------|-----------|-----------|----------|------------|------------|-----------|
| Base NTP (A) | 3.2016 | **24.57** | **0.4114** | 3.1857 | **24.19** | **0.4155** | 724 s | 5.49 GB |
| Standard MTP (B) | 3.2547 | 25.91 | 0.4064 | 3.2389 | 25.51 | 0.4106 | 1,791 s | 6.85 GB |
| PERSIST-MTP (D) | 3.2550 | 25.92 | 0.4056 | 3.2393 | 25.51 | 0.4101 | 1,812 s | 6.85 GB |

As in Phase 1, standard MTP loses to Base NTP on every quality metric at ~2.4× the training time.
The proposal D (fixed weight 0.5) is **neutral** vs.\ B: $+0.022 \pm 0.015$ val PPL paired across
seeds. This negative triggered the Phase 2b ablations G/H/I.

**Table 2. All conditions, seed 42 (val PPL / test PPL / val top-1 / train s / projection events).**

| Condition | Val PPL | Test PPL | Val top-1 | Train time | Peak mem | Proj. events |
|---|---|---|---|---|---|---|
| A Base NTP | **24.57** | **24.19** | **0.4114** | 724 s | 5.49 GB | — |
| B Standard MTP | 25.91 | 25.51 | 0.4064 | 1,791 s | 6.85 GB | 0 |
| C Immediate PCGrad | 25.93 | 25.52 | 0.4057 | 1,889 s | 6.85 GB | 4,601 |
| D PERSIST (proposal) | 25.92 | 25.51 | 0.4056 | 1,812 s | 6.85 GB | 4,596 |
| E PERSIST all-layers | 25.85 | 25.44 | 0.4060 | 1,931 s | 8.07 GB | 7,900 |
| G Balanced weighting | 25.38 | 24.98 | 0.4084 | 1,698 s | 6.85 GB | 0 |
| **H PERSIST + balanced** | **25.35** | **24.95** | 0.4082 | 1,690 s | 6.85 GB | 4,497 |
| I Sign mask | 26.37 | 25.97 | 0.4033 | 1,672 s | 6.85 GB | 4,740 |

**Table 3. Multi-seed stability (seeds 42/123/7; mean ± std over seeds).**

| Condition | Val PPL | Test PPL | Val top-1 |
|---|---|---|---|
| A Base NTP | **24.558 ± 0.021** | **24.153 ± 0.025** | **0.4118** |
| B Standard MTP | 25.938 ± 0.027 | 25.540 ± 0.034 | 0.4064 |
| D PERSIST | 25.960 ± 0.031 | 25.559 ± 0.037 | 0.4058 |
| E PERSIST all-layers | 25.889 ± 0.034 | 25.482 ± 0.040 | 0.4061 |
| G Balanced weighting | 25.384 ± 0.011 | 24.984 ± 0.013 | 0.4086 |
| **H PERSIST + balanced** | **25.363 ± 0.009** | **24.959 ± 0.009** | 0.4085 |
| I Sign mask | 26.397 ± 0.022 | 25.990 ± 0.017 | 0.4035 |

**Table 4. Paired per-seed deltas (same seed; negative = better than baseline).**

| Comparison | Δ val PPL (mean ± std) | Per-seed | Reading |
|---|---|---|---|
| G − B (weighting alone) | **−0.554 ± 0.023** | −0.531, −0.577, −0.554 | dominant effect, all seeds |
| H − G (pure PERSIST, matched weighting) | **−0.021 ± 0.013** | −0.030, −0.027, −0.006 | small, consistent, all seeds |
| H − B (full recipe) | **−0.575 ± 0.025** | −0.561, −0.604, −0.560 | best MTP vs.\ standard |
| E − B (all-layer PERSIST) | **−0.049 ± 0.014** | −0.065, −0.045, −0.037 | consistent small win |
| D − B (proposal as specified) | +0.022 ± 0.015 | +0.008, +0.021, +0.038 | neutral |
| I − B (sign mask) | **+0.460 ± 0.042** | +0.461, +0.418, +0.501 | harmful |
| B − A (standard MTP vs.\ base) | +1.380 ± 0.059 | | Phase-1 gap reproduces |
| H − A (best MTP vs.\ base) | +0.805 ± 0.034 | | gap halved, not closed |

**Success criteria** (proposal Section 6): (1) *improves over standard MTP* — **met by H**
(−0.575 ± 0.025, every seed) and E (−0.049 ± 0.014); (2) *does not fall below Base NTP* — **not
met** (H − A = +0.805 ± 0.034; the gap shrinks from 1.38 to 0.80); (3) *stable across ≥3 seeds* —
**met** (H std 0.009, smallest of all MTP conditions); (4) *overhead reported honestly* — PERSIST
adds no measurable cost over standard MTP (1,700 s vs.\ 1,828 s mean, within noise), while MTP
itself costs ~2.4× Base NTP time and +1.36 GB memory. Criterion (2) fails and is reported as such.

**Mechanism.** The balanced scheme's mean effective auxiliary weight is $\approx 0.34$ vs.\ the
fixed $0.5$: most of standard MTP's deficit at this scale was *over-weighting the auxiliary
objective*, not MTP itself. Projection then contributes a smaller, consistent refinement on top
(H < G and E < B at every seed). Sign masking (I) destroys useful auxiliary signal faster than it
removes conflict.

### Bonus: inference acceleration

**Attempt 1 — speculative decoding (negative result).** 15 prompts × {32, 128} new tokens, greedy,
KV cache on, `gpt2` target vs.\ `distilgpt2` draft, T4:

![Phase 2 multi-condition comparison](../figures/phase2_comparison.png)
*Fig. 1. Validation/test perplexity and training cost across Phase 2 conditions (seed 42 and multi-seed summary).*

![Per-layer gradient conflict diagnostics](../figures/phase2_conflict_diagnostics.png)
*Fig. 2. Per-layer cosine similarity and conflict rates between primary (+1) and auxiliary (+2) gradients across conditions.*

**Table 5. Bonus Attempt 1 — Speculative decoding (`gpt2` target + `distilgpt2` draft, T4, 15 prompts).**

| Budget | Baseline (cached) | Speculative | Speedup | Exact match |
|---|---|---|---|---|
| 32 tok | 0.320 s · 100.1 tok/s · 0.51 GB | 0.550 s · 58.2 tok/s · 0.87 GB | **0.581×** | 15/15 |
| 128 tok | 1.249 s · 102.5 tok/s · 0.52 GB | 1.745 s · 73.4 tok/s · 0.88 GB | **0.716×** | 15/15 |

Lossless but **slower**: at batch 1, short prompts, and a 124M target, the draft forward pass and
assisted-generation bookkeeping exceed the accepted-prefix savings. (KV-cache control: 0.954×/0.974×,
confirming the cached baseline.)

**Table 6. Bonus Attempt 2 (Submitted) — Fast attention (SDPA vs. eager, hash-identical FP32 weights, T4).**

| Budget | Eager | SDPA | Speedup | Throughput | Peak mem | Token agr. |
|---|---|---|---|---|---|---|
| 32 tok | 5.686 s · 84.4 tok/s | 4.794 s · 100.1 tok/s | **1.186×** | +18.6% | 1.771 GB = 1.771 GB | 100% |
| 128 tok | 22.651 s · 84.8 tok/s | 19.374 s · 99.1 tok/s | **1.169×** | +16.9% | 1.778 GB = 1.778 GB | 100% |

**Quality:** WikiText-2 val PPL 28.7703 vs.\ 28.7703 ($\Delta = 0.0000$); max
$|\Delta\text{logits}| = 6.9\times10^{-5}$; 100% greedy agreement. **Context sweep** (gen 64):
1.190× @128, 1.225× @512, 1.207× @960 — the gain holds in the $O(L^2)$ regime. **Matched FP16:**
1.199×/1.168× but agreement drops to 95.2%/86.0% of tokens (fp16 rounding perturbs near-ties), so
FP32 is the right operating point: bit-identical quality for a free ~1.18×.

## 6. Discussion

**Attribution of the improvement.** The matched budget (same steps, batch size, epoch count,
parameters) rules out extra compute or capacity as explanations, and the ablation ladder decomposes
the effect: G − B isolates *weighting* (−0.554), H − G isolates *projection at matched weighting*
(−0.021), E − B confirms projection under a different layer scope (−0.049), and C shows naive
immediate projection is no better than B (25.93 vs.\ 25.91 at seed 42) — so neither projection
*per se* nor its naive form explains the results; the weighting scheme does most of the work, with
persistent projection adding a small consistent refinement. This is a stronger control than the
originally planned monitor-only ablation, because it holds the weighting fixed.

**On the failed criterion.** H still trails Base NTP by $0.805 \pm 0.034$ PPL. The honest reading:
at one epoch on GPT-2-small, the auxiliary $+2$ objective remains a net tax even when re-weighted
and conflict-managed; MTP's reported benefits [4] likely depend on longer schedules or larger
models. We report this as a partial success (proposal met on stability, overhead, and improvement
over standard MTP; not met vs.\ base) rather than redefining success post hoc.

**Bonus analysis.** The two bonus attempts bracket the same question — where does inference time
actually go at this scale? Speculative decoding loses because verification savings are bounded by
the *draft's* cost per step, which at 124M target / 82M draft / batch 1 is not amortised
(0.59×–0.72×, lossless). Fast attention wins because it removes work from the *target's* hot path
itself — the fused kernel skips materialising the $L\times L$ matrix — yielding 1.17–1.19×
end-to-end with FP32 outputs indistinguishable from eager (PPL $\Delta = 0.0000$, max
$|\Delta\text{logits}| \approx 7\times10^{-5}$). The FP16 result (same speedup, degraded
agreement) shows the rounding sensitivity that a production deployment would have to test rather
than assume.

**Limitations.** One dataset (WikiText-2), one model size (GPT-2 small), block length 256, two
heads, one epoch, seeds {42, 123, 7}; the balanced-weighting result is a single scheme, not a
sweep over weighting functions; C ran at one seed; the bonus numbers are T4-specific (the probe
cell documents kernel availability per GPU); greedy decoding only (no sampling-based quality
evaluation). A gain here may not transfer. Unsuccessful attempts (D neutral, I harmful,
speculative decoding slower) are recorded with the same rigour as positive ones.

## 7. Conclusion

We presented PERSIST-MTP, a persistence-aware selective gradient-projection extension to standard
multi-token prediction, evaluated as an eight-condition, 3-seed matched study on WikiText-2 with
GPT-2. The study's main finding is that **auxiliary-loss weighting dominates** at this scale:
norm-balanced weighting gives $-0.554 \pm 0.023$ val PPL over standard MTP, PERSIST adds a smaller
consistent gain on top ($-0.021 \pm 0.013$), the originally proposed fixed-weight PERSIST is
neutral, and Adam-aware sign masking is harmful ($+0.460 \pm 0.042$). The best recipe (H) reaches
$25.363 \pm 0.009$ vs.\ $25.938 \pm 0.027$ for standard MTP with no measurable overhead — while
still $0.805 \pm 0.034$ behind Base NTP, which we report as a failed criterion rather than hide.
The repository provides the reproducible three-model comparison (A/B/D — demonstrated live in a
Gradio Space on free ZeroGPU), five ablations, multi-seed tables, conflict diagnostics, and full
documentation. For the inference-acceleration bonus we measured two techniques under a fair matched
protocol: speculative decoding (lossless, $0.59\times$–$0.72\times$ — negative) and **fast
attention** (SDPA vs.\ eager on hash-identical weights: **$1.18\times$ end-to-end, zero measured
quality loss — submitted**). All code runs on a free Colab/Kaggle T4 with no pre-downloaded assets.

---

## References

[1] AIE417 Project Team. *Standard Multi-Token Prediction at Small Scale: A Controlled One-Epoch Study
on WikiText-2* (Phase 1). AIE417 MTP Research, 2026. `MTP-Research/`.

[2] AIE417 Project Team. *Phase 2 Proposal: PERSIST-MTP*. `docs/phase2_proposal.md`, 2026.

[3] I. Loshchilov and F. Hutter. Decoupled Weight Decay Regularization. ICLR 2019.

[4] F. Gloeckle et al. Better & Faster Large Language Models via Multi-token Prediction. ICML 2024.

[5] S. Merity et al. Pointer Sentinel Mixture Models. arXiv:1609.07843, 2016.

[6] T. Yu et al. Gradient Surgery for Multi-Task Learning. NeurIPS 2020 (PCGrad).

[7] B. Liu et al. Conflict-Averse Gradient Descent for Multi-task Learning. NeurIPS 2021 (CAGrad).

[8] Z. Chen et al. GradNorm: Gradient Normalization for Adaptive Loss Balancing. ICML 2018.

[9] Y. Leviathan, M. Kalman, and Y. Matias. Fast Inference from Transformers via Speculative Decoding.
ICML 2023.

[10] A. Radford et al. Language Models are Unsupervised Multitask Learners. OpenAI, 2019 (GPT-2).

[11] T. Wolf et al. Transformers: State-of-the-Art NLP. EMNLP 2020 (demos).

[12] C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. Jumper. Accelerating Large
Language Model Decoding with Speculative Sampling. arXiv:2302.01318, 2023.

[13] Q. Lhoest et al. Datasets: A Community Library for NLP. EMNLP 2021 (demos).

[14] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Ré. FlashAttention: Fast and Memory-Efficient
Exact Attention with IO-Awareness. NeurIPS 2022.

---

## Reproducibility

- Notebooks: `notebooks/Phase2_PERSIST_MTP_Experiments.ipynb` (all 22 training jobs, ablations,
  multi-seed, speculative-decoding bonus cell, HF Space creation) and
  `notebooks/Bonus_Fast_Attention_SDPA_Benchmark.ipynb` (the submitted fast-attention bonus). Both
  Colab/Kaggle ready: they install dependencies and download WikiText-2 + GPT-2 at runtime.
- Implementation: `training/persist_mtp.py`, `models/gradient_monitor.py`, `models/projection.py`.
- Configs: `configs/persist_mtp.yaml` (D), `_immediate` (C), `_all_layers` (E), `mtp_balanced_G.yaml`
  (G), `persist_mtp_balanced_H.yaml` (H), `mtp_sign_mask_I.yaml` (I).
- Tests: `tests/test_projection.py`, `tests/test_monitor.py` (hand-computed, CPU, no downloads).
- Results & figures: `results/phase2_results_summary.csv`, `results/phase2_multiseed_summary.csv`,
  `results/phase2_conflict_diagnostics.csv`, `results/phase2_bonus_inference.json`,
  `results/phase2_bonus_fast_attention.json`, `reports/figures/phase2_comparison.png`,
  `reports/figures/phase2_conflict_diagnostics.png`.
- Backups: every job's result JSON, checkpoint, and log is uploaded to
  `AdhamAshraf/persist-mtp-checkpoints` under `v2/` immediately on completion; a rerun resumes by
  skipping completed jobs.
- Live demo: `AdhamAshraf/persist-mtp-demo` (Gradio, free ZeroGPU — 3-model comparison + Fast Attention tab)
  and `AdhamAshraf/persist-mtp-results` (static results page).

Run (Colab/Kaggle GPU): execute all cells of `Phase2_PERSIST_MTP_Experiments.ipynb` (single seed by
default; `SEEDS = [42, 123, 7]` for the full multi-seed study) and of
`Bonus_Fast_Attention_SDPA_Benchmark.ipynb` for the bonus benchmark. Each run takes ~5–8 min (bonus)
to a few hours (full 22-job study on 2× T4).
