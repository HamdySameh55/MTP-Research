# Phase 2 Proposal: PERSIST-MTP

> **Status: proposal only.** PERSIST-MTP was not implemented, trained, or evaluated in Phase 1. No numerical result in this repository belongs to PERSIST-MTP.

## 1. Question

Phase 1 found that a two-head standard MTP model was worse than Base NTP on next-token validation and test metrics under a one-epoch WikiText-2 budget. An exploratory notebook diagnostic also showed that the cosine similarity between the offset-`+1` and offset-`+2` gradients declined with depth and was negative in the final Transformer block on average.

The Phase 2 question is:

> Can **persistent** late-layer gradient conflict be detected reliably during training, and can a **selective** projection of the auxiliary gradient reduce it without discarding useful auxiliary signal or paying an unacceptable compute cost?

This is deliberately narrower than "make MTP work". It tests a mechanism and a detection rule.

## 2. Why persistence?

A naive response to negative cosine similarity is to project gradients whenever the current batch shows conflict. That is close in spirit to PCGrad [6], which projects a task gradient onto the normal plane of another task gradient when their dot product is negative. Applying this at every step has three problems:

1. **Noise.** A single batch can show negative similarity by chance, especially with small batches.
2. **Cost.** Per-step, per-layer projection adds gradient reductions and bookkeeping to every update.
3. **Over-correction.** The auxiliary gradient may be locally opposed but globally useful; repeatedly removing it can suppress the signal the auxiliary head was meant to provide.

PERSIST-MTP therefore separates **detection** from **intervention**. It projects only when a layer has shown conflict over a rolling window and for several consecutive checks. The hypothesis is that persistent conflict is more likely to reflect a stable optimisation incompatibility than a one-batch fluctuation.

This is not CAGrad [7], which computes a conflict-averse update direction, and it is not GradNorm [8], which adapts loss weights by gradient norms. It is an asymmetric, persistence-gated projection inspired by the PCGrad idea. The differences should be stated explicitly in any Phase 2 write-up.

## 3. Proposed algorithm

### 3.1 Notation

For a shared Transformer block $\ell$:

- $g_\ell^{p}$: gradient of the primary offset-`+1` loss with respect to the block's parameters;
- $g_\ell^{a}$: gradient of the auxiliary offset-`+2` loss with respect to the same parameters;
- $c_\ell(t)$: cosine similarity at training step $t$;
- $\mu_\ell(t)$: mean of the last $w$ values of $c_\ell$;
- $\tau$: conflict threshold (initially 0);
- $c$: number of consecutive checks below $\tau$ required to activate projection;
- $\lambda$: auxiliary loss weight (0.5 in Phase 1).

### 3.2 Monitoring

After the forward pass and before the optimizer step, compute per-layer gradients for the two losses. This can be done with two backward passes and retained graphs, or with per-layer hooks that capture both gradients. For each selected layer:

$$
c_\ell(t) = \frac{\langle g_\ell^{p}, g_\ell^{a}\rangle}{\lVert g_\ell^{p}\rVert_2 \, \lVert g_\ell^{a}\rVert_2 + \varepsilon}.
$$

Maintain a FIFO window of the last $w$ values and compute $\mu_\ell(t)$. A layer is **persistently conflicted** at check $t$ when:

$$
\mu_\ell(t) < \tau \quad \text{for } c \text{ consecutive checks}.
$$

### 3.3 Selective projection

When a layer is persistently conflicted, project the auxiliary gradient onto the normal plane of the primary gradient if their current dot product is negative:

$$
\tilde{g}_\ell^{a} =
\begin{cases}
g_\ell^{a} - \dfrac{\langle g_\ell^{a}, g_\ell^{p}\rangle}{\lVert g_\ell^{p}\rVert_2^2} g_\ell^{p}, & \text{if } \langle g_\ell^{a}, g_\ell^{p}\rangle < 0,\\[2mm]
g_\ell^{a}, & \text{otherwise}.
\end{cases}
$$

The combined gradient for that layer is $g_\ell^{p} + \lambda \tilde{g}_\ell^{a}$. Layers that are not persistently conflicted keep the ordinary combined gradient. Projection is released when the rolling mean rises above $\tau$.

### 3.4 Pseudocode

```text
for each training batch:
    forward pass -> L_primary, L_auxiliary
    compute g_primary[l], g_auxiliary[l] for selected layers l

    for l in selected_layers:
        c[l] = cosine(g_primary[l], g_auxiliary[l])
        window[l].append(c[l])
        mu[l] = mean(window[l])
        update consecutive-below-threshold counter

        if persistent_conflict(l):
            if dot(g_auxiliary[l], g_primary[l]) < 0:
                g_auxiliary[l] = project(g_auxiliary[l], g_primary[l])
        else:
            keep g_auxiliary[l] unchanged

    combine g_primary + lambda * g_auxiliary
    optimizer step
```

The primary loss is never projected or down-weighted. Only the auxiliary contribution is modified, and only in selected shared layers.

## 4. Initial hyperparameters

These are starting points for an ablation, not tuned values:

| Parameter | Initial value | Rationale |
|---|---|---|
| Selected layers | Final 4 blocks (8–11) | Phase 1 conflict concentrated in layers 9–11 |
| Window $w$ | 50 steps | Smooth batch noise without lagging too far |
| Consecutive checks $c$ | 3 | Require repeated evidence before intervening |
| Threshold $\tau$ | 0.0 | Negative cosine is the natural conflict boundary |
| Auxiliary weight $\lambda$ | 0.5 | Match Phase 1; do not confound the test |
| Check interval | Every step or every 10 steps | Ablate cost vs. responsiveness |

## 5. Ablations

| ID | Condition | Purpose |
|---|---|---|
| A | Base NTP | Lower-cost reference |
| B | Standard MTP | Reproduce Phase 1 behaviour |
| C | Immediate projection, all shared layers | Naive PCGrad-style control |
| D | PERSIST-MTP, final 4 layers | Primary proposal |
| E | PERSIST-MTP, all shared layers | Test whether early layers matter |
| F | Persistence monitor only, no projection | Isolate the effect of detection/logging |
| G | Vary $w$, $c$, $\tau$ | Sensitivity to the persistence rule |
| H | Symmetric projection | Compare asymmetric vs. symmetric PCGrad-style updates |

The minimum credible study is A–E with at least three seeds. Conditions F–H are follow-ups if the primary result is promising.

## 6. Evaluation

### Primary

- Validation next-token loss and perplexity on head 1, token-weighted as in Phase 1.
- Test metrics reported once after the protocol is fixed.

### Secondary

- Per-head validation losses (offset `+1` and `+2`).
- Layer-wise mean cosine similarity and conflict rate over training.
- Training time and peak allocated GPU memory.
- Stability across seeds (mean and spread, not just the best run).
- Auxiliary-head gradient norm and parameter drift, to check that projection is not simply disabling the auxiliary head.

### Success criteria

PERSIST-MTP would be considered promising only if:

1. it improves validation perplexity over standard MTP at a matched one-epoch budget;
2. it does not fall below the Base NTP baseline;
3. the improvement is stable across at least three seeds; and
4. the overhead is reported honestly, even if it is large.

A negative result is acceptable and informative. The repository should record it with the same rigor as a positive one.

## 7. Compute estimate

The archived runs took 289.5 s (Base) and 349.0 s (MTP) on an unrecorded GPU. A 15-run ablation (A–E × 3 seeds) is therefore on the order of a few GPU-hours before monitoring overhead, but this is only an estimate. The Phase 2 implementation should log actual time and peak memory per run. Do not claim a compute budget that was not measured.

## 8. Risks and failure modes

- **Projection removes useful signal.** The auxiliary head may help through a direction that is locally opposed to the primary gradient. Monitor per-head losses and representation drift.
- **Threshold sensitivity.** A threshold of zero is principled but may be too strict or too loose. The rolling window adds two more hyperparameters.
- **Monitor overhead.** Two backward passes or gradient hooks increase cost; this may erase any quality benefit.
- **Layer selection leakage.** Choosing the final four layers from the Phase 1 diagnostic and then evaluating on the same test set would be adaptive. The protocol must fix layer scope before the final test evaluation and should use validation for selection.
- **Single-dataset overfitting.** A gain on WikiText-2 may not transfer. A second dataset or model size is desirable before a general claim.
- **False confidence from one seed.** Require multiple seeds and report variance.
- **Implementation bugs.** Per-layer projection is easy to get subtly wrong (shared parameters, tied weights, gradient accumulation). Unit tests should compare projected gradients against a hand-computed example.

## 9. Implementation plan (not started)

If Phase 2 is approved, the minimal implementation would add:

```text
training/persist_mtp.py       # training entry point
models/gradient_monitor.py    # rolling-window cosine monitor
models/projection.py          # projection and combination logic
configs/persist_mtp.yaml      # initial configuration
tests/test_projection.py      # hand-computed projection cases
tests/test_monitor.py         # window and persistence logic
```

The Phase 1 code should remain unchanged so that conditions A and B stay reproducible. PERSIST-MTP should be a new code path, not a silent modification of `models/objectives.py`.

## 10. What is not claimed

- PERSIST-MTP has not been implemented.
- No Phase 2 training run exists.
- No result in the paper, README, or reports belongs to PERSIST-MTP.
- The Phase 1 gradient table is exploratory and is not tied to the archived checkpoint.
- The proposed method is inspired by PCGrad but is not identical to it, and it is not CAGrad or GradNorm.

## References

See Section 9 and the reference list of `reports/paper/MTP_Phase1_Paper.md`, in particular:

- PCGrad: Yu et al., NeurIPS 2020.
- CAGrad: Liu et al., NeurIPS 2021.
- GradNorm: Chen et al., ICML 2018, PMLR 80:794–803.
