# Standard Multi-Token Prediction at Small Scale: A Controlled One-Epoch Study on WikiText-2

**Author:** AIE417 Project Team  
**Project:** AIE417 — Multi-Token Prediction (MTP), Phase 1  
**Date:** December 2026

---

## Abstract

Multi-token prediction (MTP) augments a causal language model with auxiliary heads that predict tokens beyond the immediate next position. It has been proposed as a way to improve sample efficiency and representation learning, but its benefit depends on scale, context length, and the optimisation budget. This paper reports a controlled Phase 1 comparison between a GPT-2 next-token prediction (NTP) baseline and a two-head standard MTP model on WikiText-2 Raw. Both models start from the same pretrained GPT-2 weights, share the same data order, optimiser, batch size, and one-epoch budget, and are evaluated on the same next-token objective using the primary head only. On the archived run, the baseline attains a validation loss of 3.199965 and a test loss of 3.183700, while standard MTP attains 3.255976 and 3.239813. The differences are small but consistent: MTP loss is 1.75% higher on validation and 1.76% higher on test, and top-1 accuracy is lower by 0.49 and 0.51 percentage points, respectively. MTP also increases training time by 20.55% and peak allocated GPU memory by 34.33%. An exploratory gradient diagnostic recorded in the original notebook shows positive alignment in early layers and negative cosine similarity in the final Transformer block for four of five checked batches. Because the study contains one run per model and the saved notebook outputs do not precisely match the archived result files, these findings are descriptive rather than conclusive. We report the contradiction explicitly, treat the archived JSON/CSV files as authoritative, and propose—but do not implement—a persistence-aware, selective gradient-projection extension for Phase 2.

**Keywords:** multi-token prediction, causal language modelling, GPT-2, WikiText-2, gradient conflict, reproducibility

---

## 1. Introduction

The standard training objective for a decoder-only language model is next-token prediction: at every position, the model assigns a probability to the token that follows. This objective is simple, stable, and compatible with the causal attention mask used at inference time. However, a single next-token signal may provide a relatively narrow learning signal per sequence position. Multi-token prediction (MTP) asks the model to predict several future tokens at once, typically with independent output heads operating on a shared trunk. Gloeckle et al. [4] report improved sample efficiency and downstream performance in large-scale code and natural-language experiments, with no training-time overhead in their setting because additional heads are used only during training.

Whether those benefits survive at small scale, short context, and a single epoch is an empirical question. The present project is a Phase 1 investigation with a deliberately narrow scope:

1. reconstruct the final Base NTP and standard MTP implementations from the original notebook;
2. audit the notebook, checkpoints, and archived result files;
3. compare the two models under a matched training and evaluation protocol;
4. report the results and their uncertainty honestly; and
5. separate a Phase 2 research proposal from the completed Phase 1 work.

The main empirical finding is negative for standard MTP in this regime: the baseline is better on the primary next-token objective, and MTP costs more time and memory. This does not show that MTP is ineffective in general. It shows that, for a 125M-parameter GPT-2 model trained for one epoch on WikiText-2 with 256-token blocks and a fixed auxiliary weight, the additional objective did not improve next-token quality.

The contributions of this report are:

- a reproducible repository that reconstructs the final notebook implementation rather than the obsolete earlier variant;
- a verified comparison of the archived Base NTP and standard MTP results, including derived relative differences and cost measurements;
- an explicit audit of inconsistencies between the notebook's saved outputs and the archived JSON/CSV artifacts;
- an exploratory analysis of gradient alignment, clearly labelled as non-causal and not tied to the archived checkpoint; and
- a concrete, testable Phase 2 proposal (PERSIST-MTP) that is *not* claimed to have been implemented.

## 2. Related Work

**Causal language modelling.** GPT-2 [1] is a decoder-only Transformer [2] trained with a causal next-token objective. The architecture used here is the 124M-parameter GPT-2 "small" configuration: 12 Transformer blocks, 768 hidden units, 12 attention heads, a vocabulary of 50,257 byte-pair tokens, and a maximum context of 1,024 positions. The language-model head is tied to the token embedding matrix. The present study fine-tunes this pretrained model rather than training from scratch.

**Multi-token prediction.** Gloeckle et al. [4] train $n$ independent output heads on a shared trunk to predict the next $n$ tokens. They argue that the auxiliary objectives encourage planning-oriented representations and report improved sample efficiency. The implementation studied here is a two-head instantiation: the original language-model head predicts offset $+1$, and one auxiliary residual head predicts offset $+2$. The auxiliary head reuses the tied language-model projection, so the additional parameters are confined to a hidden-to-hidden residual projection.

**Gradient conflict in multi-task learning.** When several losses share parameters, their gradients may point in incompatible directions. PCGrad [6] projects a task gradient onto the normal plane of another task gradient when their cosine similarity is negative. CAGrad [7] formulates conflict-averse gradient descent as a constrained update that seeks a compromise direction. GradNorm [8] adaptively balances loss magnitudes across tasks. These methods motivate the Phase 2 proposal in Section 9, but none of them was used in the Phase 1 training runs.

**Data and optimisation.** WikiText-2 Raw [5] is a small English word-level corpus commonly used for language-modelling benchmarks. It is distributed under CC BY-SA 3.0 and GFDL terms. AdamW [3] decouples weight decay from the adaptive gradient update and is the optimiser used in the original experiment. Mixed-precision FP16 training with dynamic loss scaling was used on CUDA.

## 3. Method

### 3.1 Base next-token prediction

Let $x = (x_1, \ldots, x_T)$ be a sequence of token ids. The Base NTP model embeds $x$, applies $L$ causal Transformer blocks, and projects each hidden state $h_t \in \mathbb{R}^{d}$ to vocabulary logits $z_t \in \mathbb{R}^{V}$ through the tied language-model head. The training loss is the token-averaged cross-entropy

$$
\mathcal{L}_{\mathrm{NTP}} = -\frac{1}{T-1}\sum_{t=1}^{T-1}\log p_\theta(x_{t+1}\mid x_{\leq t}).
$$

At evaluation time, the same shift is applied: the logits at position $t$ are compared with the token at position $t+1$. The final position has no next token and is discarded.

### 3.2 Standard two-head MTP

The MTP model shares one GPT-2 backbone. Head 1 is the original language-model head and predicts offset $+1$. Head 2 receives the same backbone hidden state $h_t$ and applies a residual projection

$$
\tilde{h}_t = h_t + \operatorname{GELU}(W_2 h_t + b_2),
$$

followed by the same tied language-model projection. The weights $W_2$ and $b_2$ are initialised to zero, so $\tilde{h}_t = h_t$ exactly at step 0. This zero-initialised residual design lets the auxiliary head begin as a copy of the primary head and learn a deviation during training, instead of injecting a random transformation into the shared representation. It is the final implementation in cell 6 of the original notebook. An earlier cell-5 version used a plain `Linear + GELU` block with neither a residual connection nor zero initialisation; that version is obsolete and is not the model studied here.

### 3.3 Targets, masking, and objective

For head $i$ (with offset $i$), the target at position $t$ is $x_{t+i}$. The final $i$ positions of the target tensor are set to the ignore index $-100$, and the same ignore index is propagated from padded input positions. The per-head loss is the mean cross-entropy over that head's valid positions:

$$
\mathcal{L}_i = -\frac{1}{|\mathcal{V}_i|}\sum_{t\in\mathcal{V}_i}\log p_\theta^{(i)}(x_{t+i}\mid x_{\leq t}),
$$

where $\mathcal{V}_i$ is the set of positions with a valid target. The training objective is the fixed weighted sum

$$
\mathcal{L}_{\mathrm{MTP}} = 1.0\,\mathcal{L}_1 + 0.5\,\mathcal{L}_2.
$$

The weights do not sum to one; they are coefficients on per-head mean losses, exactly as in the notebook. No gradient projection, dynamic weighting, or conflict-aware update is applied in Phase 1.

### 3.4 Parameter accounting

The Base NTP model has **124,439,808** unique trainable parameters. The MTP model has **125,030,400**, an increase of **590,592** parameters (0.47%). The difference is exactly the auxiliary residual projection:

$$
768 \times 768 + 768 = 590{,}592.
$$

A naive sum over state-dict tensors reports 163,037,184 and 163,627,776 entries because the tied token embedding and language-model head are stored twice. Those larger numbers are not parameter counts and should not be used in comparisons. The raw state dicts contain 149 and 151 tensors, respectively.

### 3.5 Evaluation protocol

Both models are evaluated with the same next-token metric:

- **Loss:** sum of cross-entropy over all valid next-token positions divided by the total number of valid positions. This is token-weighted, not an average of batch means.
- **Perplexity:** $\exp(\text{loss})$.
- **Top-1 accuracy:** fraction of positions where the arg-max logit equals the target token.

For MTP, only head 1 (offset $+1$) is used for the headline metrics. This is the fair comparison with Base NTP: both models are scored on the same next-token task, and the auxiliary head is a training signal rather than an inference-time requirement. The test split is reported but was not used for model selection or hyperparameter tuning.

## 4. Experimental Setup

| Item | Setting |
|---|---|
| Dataset | WikiText-2 Raw (`Salesforce/wikitext`, `wikitext-2-raw-v1`) |
| Tokenizer | GPT-2 byte-pair tokenizer |
| Base model | Pretrained GPT-2 (124M configuration) |
| Block size | 256 tokens |
| Training blocks | 9,486 |
| Validation blocks | 980 |
| Test blocks | 1,123 |
| Batch size | 8 blocks |
| Optimiser steps | 1,186 |
| Learning rate | $5\times10^{-5}$ |
| Optimiser | AdamW, weight decay 0.01, betas (0.9, 0.999), eps $10^{-8}$ |
| Epochs | 1 |
| Precision | FP16 autocast with dynamic loss scaling on CUDA |
| Seed | 42 |
| MTP heads | 2 (offsets +1 and +2) |
| MTP loss weights | [1.0, 0.5] |
| Evaluation batch size | 8 |
| Hardware | Single CUDA GPU (model not recorded in the notebook) |

The data pipeline concatenates each split with blank lines, tokenises the resulting string, truncates the leftover tokens that do not fill a complete block, and reshapes the remainder into 256-token blocks. The training order is a seeded CPU `randperm`. The Base NTP model is fine-tuned first; the MTP model is then created from a fresh pretrained GPT-2 backbone and trained with the same block order and optimiser settings. Both runs use one epoch.

The original run was executed on a CUDA GPU, but the GPU model is not recorded in the notebook or backup artifacts. Peak memory is therefore reported as the measured `torch.cuda.max_memory_allocated()` value and should be interpreted as device-specific. The reconstruction and test environment used for this report had no CUDA device; no GPU timing or memory measurement was repeated.

## 5. Results

### 5.1 Primary quality metrics

The authoritative archived metrics are shown in Table 1. They come from `results/base_results.json`, `results/mtp_results.json`, `results/base_test_results.json`, and `results/mtp_test_results.json`, which match the values in `results/model_comparison.csv`.

**Table 1. Validation and test metrics (primary head for MTP).**

| Model | Val loss | Val PPL | Val top-1 | Test loss | Test PPL | Test top-1 |
|---|---:|---:|---:|---:|---:|---:|
| Base NTP | 3.199965 | 24.531673 | 0.411192 | 3.183700 | 24.135880 | 0.415512 |
| Standard MTP | 3.255976 | 25.944929 | 0.406287 | 3.239813 | 25.528937 | 0.410424 |

Base NTP is better on every quality metric. The gaps are small in absolute terms but consistent across validation and test. Table 2 expresses them as differences and relative changes.

**Table 2. MTP minus Base differences. Negative accuracy differences mean MTP is worse.**

| Metric | Validation | Test |
|---|---:|---:|
| Loss difference (nats) | +0.056011 | +0.056113 |
| Loss difference (%) | +1.7504% | +1.7625% |
| Perplexity difference | +1.413256 | +1.393057 |
| Perplexity difference (%) | +5.7609% | +5.7717% |
| Top-1 difference (percentage points) | −0.4906 | −0.5088 |
| Top-1 relative difference | −1.1931% | −1.2245% |

![Validation and test loss, perplexity, and top-1 accuracy for Base NTP and Standard MTP.](../figures/paper_quality_panel.png)

*Figure 1. Primary-head language-modelling quality after one epoch: (a) cross-entropy loss, (b) perplexity, and (c) top-1 accuracy. Lower is better for (a) and (b); higher is better for (c).*

### 5.2 Training cost

**Table 3. Measured training cost and model size.**

| Quantity | Base NTP | Standard MTP | Difference |
|---|---:|---:|---:|
| Training time (s) | 289.5 | 349.0 | +59.5 (+20.55%) |
| Peak allocated GPU memory (GB) | 5.04 | 6.77 | +1.73 (+34.33%) |
| Unique parameters | 124,439,808 | 125,030,400 | +590,592 (+0.47%) |

The MTP model is only 0.47% larger, but its training step is substantially more expensive in this implementation. The auxiliary head adds a hidden-to-hidden projection and a second vocabulary projection over the full 50,257-token vocabulary, and the combined objective builds a larger backward graph through the shared trunk. The measured 20.55% time increase and 34.33% memory increase are therefore plausible, though they are single-run measurements on an unrecorded GPU.

![Training time and peak GPU memory.](../figures/efficiency_comparison.png)

*Figure 2. Measured overhead of the two-head MTP objective.*

### 5.3 Exploratory gradient alignment

The original notebook also contains an exploratory diagnostic that computes, for each Transformer block, the cosine similarity between the gradient of the offset-$+1$ loss and the gradient of the offset-$+2$ loss on validation batches. Table 4 reproduces the last five rows of the saved output for five batches of size 2. The full twelve-layer table is in `results/gradient_diagnostics_notebook.json`.

**Table 4. Gradient cosine similarity from the notebook's saved output (5 validation batches).**

| Layer | Mean cosine | Conflict batches | Conflict rate |
|---:|---:|---:|---:|
| 7 | 0.3344 | 0 / 5 | 0% |
| 8 | 0.1954 | 0 / 5 | 0% |
| 9 | 0.1385 | 1 / 5 | 20% |
| 10 | 0.0467 | 3 / 5 | 60% |
| 11 | −0.1037 | 4 / 5 | 80% |

![Mean gradient cosine similarity by Transformer block.](../figures/gradient_alignment.png)

*Figure 3. Exploratory gradient alignment in the notebook's saved output. Negative values are labelled conflicts by the diagnostic, not by a training intervention.*

The pattern is a monotone decline in alignment with depth: layers 0–7 have positive mean cosine similarity above 0.33, layer 8 falls to 0.195, and the final block is negative on average. A separate single-batch check in cell 24 reports head losses of 2.8435 and 5.1456 and a layer-11 cosine of −0.2171, with one conflicting layer out of twelve. The auxiliary head's higher loss is expected because offset $+2$ is a harder target than offset $+1$; it is not evidence that the auxiliary head is untrained.

These numbers are **exploratory and not causal**. They come from the notebook's saved display output, which belongs to a run whose metrics differ slightly from the archived artifacts. The notebook does not record a run identifier that ties this table to `standard_mtp.pt`. The diagnostic also uses only five small validation batches, computes gradients on a single trained model rather than over training, and applies no intervention. It motivates the Phase 2 question—whether persistent late-layer conflict can be detected and reduced—but it does not establish that conflict caused the MTP regression.

## 6. Discussion

### 6.1 Why did standard MTP not improve the primary metric?

Several explanations are consistent with the observed result, and the experiment does not distinguish among them.

**Training budget.** The models are fine-tuned for a single epoch on 9,486 blocks. MTP is often motivated as a sample-efficiency method, but any benefit must emerge within 1,186 optimiser steps. An auxiliary objective that reshapes representations may need more updates before it pays off, while its immediate effect can be to slow the primary objective's descent.

**Context length.** The block size is 256 tokens, much shorter than the 1,024-token context used in large MTP studies. Predicting offset $+2$ within a 256-token window is still well defined, but the effective supervisory signal per sequence and the opportunity for long-range planning are limited.

**Fixed loss weight.** The weight of 0.5 on the auxiliary loss was chosen heuristically, not tuned. A larger weight may over-emphasise a harder target; a smaller weight may make the extra head irrelevant. The experiment cannot separate the effect of the objective from the effect of this coefficient.

**Evaluation target.** The headline metric is next-token loss from head 1. The auxiliary head is not evaluated directly, and a model could improve at offset $+2$ while slightly degrading offset $+1$. The archived results do not include a full per-head validation table, so this possibility remains untested. The exploratory single-batch losses are not a substitute for a proper per-head evaluation.

**Optimisation interference.** The gradient diagnostic shows that the two losses become less aligned with depth and are negatively aligned in the final block on average. If the auxiliary gradient repeatedly opposes the primary gradient in shared late layers, the shared parameters may settle in a compromise that is worse for next-token prediction. This is a hypothesis, not a measured causal mechanism.

### 6.2 What the result does and does not mean

The result does **not** show that multi-token prediction is generally ineffective. It is a single-seed, single-dataset, single-budget comparison of one two-head design. Large-scale MTP results differ in model size, data, context length, head count, and training duration. The appropriate conclusion is narrower: under this controlled small-scale protocol, the additional objective did not improve next-token quality and imposed a measurable cost.

The result also does not show that the MTP implementation is broken. The checkpoint audit confirms that the auxiliary head has non-zero weights after training, that all tensors are finite float32 values, and that the shared embedding and language-model head remain tied. The model trains and evaluates; the question is whether the objective is beneficial, not whether it runs.

### 6.3 Implications for Phase 2

The exploratory gradient pattern suggests a specific hypothesis worth testing: late-layer conflict may be intermittent, and intervening on every negative-cosine step may be unnecessary or harmful. Phase 2 should therefore separate *detection* from *intervention*. A persistence-aware monitor can ask whether conflict is sustained over a rolling window before projecting gradients, and an ablation can compare selective late-layer projection with projection over all shared layers. This is the motivation for PERSIST-MTP in Section 9.

## 7. Limitations

1. **Single run per model.** There is one seed and one training run per architecture. No confidence intervals, variance estimates, or significance tests are available. The observed ordering is consistent across validation and test, but it is still one realisation.
2. **No retraining for this report.** The numerical results are the archived Phase 1 artifacts. The reconstructed code was tested for correctness on CPU, but the GPU training was not repeated. This report therefore verifies artifacts and implementation structure, not bitwise reproducibility of the original run.
3. **Notebook/artifact mismatch.** The notebook's saved outputs contain slightly different metrics from the archived JSON/CSV files. The JSON/CSV files are treated as authoritative because they match the supplied reference values and the model comparison table. The mismatch is documented rather than hidden.
4. **Unverified gradient provenance.** The gradient table is a saved notebook output, not a recomputation from the archived checkpoint. It is labelled exploratory throughout.
5. **Unrecorded hardware.** The GPU model is not recorded, so the time and memory numbers are device-specific and cannot be generalised to other hardware.
6. **Narrow scope.** One dataset, one model size, one context length, one epoch, two heads, and one fixed loss weight. No hyperparameter search was performed.
7. **Primary-head evaluation only.** The headline comparison does not measure offset-$+2$ accuracy or the auxiliary head's contribution to representation quality. A full per-head evaluation is left to future work.
8. **No causal claim about gradient conflict.** The diagnostic establishes correlation between depth and reduced alignment on a small sample; it does not show that conflict caused the metric difference.

## 8. Reproducibility and Artifact Integrity

The repository separates code, configuration, results, and documentation. The original notebook is stored unchanged at `notebooks/SELECTED_original.ipynb`; its SHA-256 is `8419f10e4af6a23e6f151680fb5ceb966b8f44a5af864b0a08e93c450a079fa7`, and its size is 314,726 bytes. It contains 42 cells: 39 stored as code and 3 as markdown. Thirteen code-typed cells do not parse as Python—two contain markdown prose and eleven contain horizontal rules (`---`)—and they are preserved unchanged and listed in `reports/Notebook_Audit.md`.

The large checkpoints are not committed to Git. They are documented in `checkpoints/README.md` with their sizes and SHA-256 values:

| Checkpoint | Size (bytes) | SHA-256 |
|---|---:|---|
| `base_ntp.pt` | 497,815,217 | `0da713c727a6fda6694dfce2fdf7ffdf678694e28a3627dc1cc4e3544f74c686` |
| `standard_mtp.pt` | 500,177,951 | `c14906615674880e1322bd748cd6e80157069f6037c79b004e1f82143f0e7ef0` |

Both checkpoints load with `torch.load(..., weights_only=True)`. The baseline has 149 state-dict tensors with `transformer.*` and `lm_head.*` keys; the MTP checkpoint has 151 tensors with `backbone.*`, `lm_head.*`, and `extra.0.*` keys. All tensors are float32 and finite, and the token embedding is tied to the language-model head in both checkpoints.

The archived ZIP was verified against its extracted directory: all seven files match in size and SHA-256, with no extra or missing entries. The result JSON files match the authoritative values to the last recorded decimal, and the CSV matches the JSON. `pytest` tests cover target construction, masking, objectives, model shapes, residual-head initialisation, gradient flow, metrics, data blocks, result-file consistency, notebook integrity, and optionally the large checkpoints.

The reconstructed training and evaluation scripts are provided, but they were not used to regenerate the reported metrics. On a CUDA machine, the intended commands are:

```bash
python -m training.train_base --config configs/base_ntp.yaml
python -m training.train_mtp  --config configs/standard_mtp.yaml
python -m evaluation.evaluate_checkpoints --kind base --checkpoint checkpoints/base_ntp.pt --split test
python -m evaluation.evaluate_checkpoints --kind mtp --checkpoint checkpoints/standard_mtp.pt --split test
```

## 9. Phase 2 Proposal: PERSIST-MTP (Not Implemented)

> **Status:** proposal only. PERSIST-MTP was not implemented, trained, or evaluated in Phase 1. No result in this paper should be attributed to it.

### 9.1 Motivation

The Phase 1 diagnostic suggests that primary and auxiliary gradients are well aligned in early layers but become nearly orthogonal or negative in late layers. A naive response is to apply PCGrad-style projection at every step where the cosine similarity is negative. That approach has two problems. First, per-step projection over all shared parameters adds compute and may discard useful auxiliary signal. Second, a single negative batch may be noise rather than a persistent conflict. The Phase 2 hypothesis is that **persistent** conflict, detected over a rolling window in a small set of late shared layers, is a better intervention target than instantaneous conflict everywhere.

### 9.2 Proposed mechanism

PERSIST-MTP would add the following training-time monitor and intervention:

1. **Monitor.** For each shared Transformer block in a selected set (initially the final $m$ blocks), compute the cosine similarity between the primary-head gradient and the auxiliary-head gradient on each training batch.
2. **Smooth.** Maintain a rolling window of the last $w$ similarities per layer. A layer is *persistently conflicted* when its window mean is below a threshold $\tau$ for $c$ consecutive windows.
3. **Project selectively.** When a layer is persistently conflicted, project only the auxiliary gradient onto the normal plane of the primary gradient for that layer, following the PCGrad intuition [6]. Leave early layers and non-conflicted layers unchanged.
4. **Release.** Stop projecting when the window mean rises above $\tau$, so the intervention is adaptive rather than permanent.

The primary objective remains next-token cross-entropy. The auxiliary objective and the [1.0, 0.5] weights are unchanged in the first implementation so that the comparison isolates the effect of selective projection.

### 9.3 Planned ablations

| Factor | Conditions |
|---|---|
| Layer scope | Final 2–4 blocks vs. all shared blocks |
| Trigger | Rolling-window persistence vs. immediate negative cosine |
| Window / threshold | Pre-registered small grid over $w$ and $\tau$ |
| Projection target | Auxiliary gradient only vs. symmetric projection |
| Control | Standard MTP and Base NTP under the same budget |

### 9.4 Evaluation and success criteria

The primary metric is validation next-token perplexity on the primary head, with test perplexity reported once. Secondary metrics are per-head losses, gradient conflict rate by layer, training time, and peak memory. A Phase 2 result would be considered promising only if it improves validation perplexity over standard MTP at a matched budget without regressing below the Base NTP baseline, and if the gain is stable across at least three seeds. A negative result—no improvement, or improvement only at unacceptable overhead—would also be informative and would be reported.

### 9.5 Risks

Selective projection may remove a useful learning signal, especially if the auxiliary head is helping via a direction that is only locally opposed to the primary gradient. Thresholds and window lengths introduce new hyperparameters, and the monitor itself adds overhead. The proposal therefore treats persistence detection as an ablation, not an assumption, and requires multiple seeds before any claim of benefit.

## 10. Conclusion

This Phase 1 study compared a GPT-2 next-token baseline with a two-head standard MTP model under a matched one-epoch WikiText-2 protocol. The baseline achieved lower validation and test loss, higher top-1 accuracy, and lower training cost. The MTP model was only 0.47% larger but required 20.55% more training time and 34.33% more peak GPU memory. The archived results are internally consistent, the checkpoints are structurally sound, and the original notebook is preserved unchanged. An exploratory diagnostic suggests late-layer gradient conflict, but the evidence is insufficient for a causal claim. The appropriate next step is a carefully ablated persistence-aware intervention, proposed here as PERSIST-MTP and explicitly left unimplemented.

## References

[1] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever. "Language Models are Unsupervised Multitask Learners." OpenAI, 2019. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf

[2] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin. "Attention Is All You Need." Advances in Neural Information Processing Systems 30 (NeurIPS 2017). https://arxiv.org/abs/1706.03762

[3] I. Loshchilov and F. Hutter. "Decoupled Weight Decay Regularization." International Conference on Learning Representations (ICLR 2019). https://arxiv.org/abs/1711.05101

[4] F. Gloeckle, B. Youbi Idrissi, B. Rozière, D. Lopez-Paz, and G. Synnaeve. "Better & Faster Large Language Models via Multi-token Prediction." Proceedings of the 41st International Conference on Machine Learning (ICML 2024), PMLR 235:15706–15734. https://proceedings.mlr.press/v235/gloeckle24a.html

[5] S. Merity, C. Xiong, J. Bradbury, and R. Socher. "Pointer Sentinel Mixture Models." arXiv:1609.07843, 2016. https://arxiv.org/abs/1609.07843

[6] T. Yu, S. Kumar, A. Gupta, S. Levine, K. Hausman, and C. Finn. "Gradient Surgery for Multi-Task Learning." Advances in Neural Information Processing Systems 33 (NeurIPS 2020). https://papers.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html

[7] B. Liu, X. Liu, X. Jin, P. Stone, and Q. Liu. "Conflict-Averse Gradient Descent for Multi-task Learning." Advances in Neural Information Processing Systems 34 (NeurIPS 2021). https://papers.nips.cc/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html

[8] Z. Chen, V. Badrinarayanan, C.-Y. Lee, and A. Rabinovich. "GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks." Proceedings of the 35th International Conference on Machine Learning (ICML 2018), PMLR 80:794–803. https://proceedings.mlr.press/v80/chen18a.html

[9] T. Wolf, L. Debut, V. Sanh, et al. "Transformers: State-of-the-Art Natural Language Processing." Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, pp. 38–45. https://aclanthology.org/2020.emnlp-demos.6/

[10] Q. Lhoest, A. Villanova del Moral, Y. Jernite, et al. "Datasets: A Community Library for Natural Language Processing." Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, pp. 175–184. https://aclanthology.org/2021.emnlp-demo.21/

---

## Appendix A. Derived Values

The following values are computed directly from the authoritative JSON files and are covered by `tests/test_results.py`:

- Validation loss difference: $3.255976166833921 - 3.199965056335034 = 0.056011110498887$.
- Test loss difference: $3.239812584163786 - 3.1836995344665024 = 0.056113049697284$.
- Validation perplexity ratio: $25.9449287554967 / 24.531672955571043 = 1.0576094342397759$.
- Test perplexity ratio: $25.528936771942675 / 24.13588010736652 = 1.057717251593033$.
- Training-time ratio: $349.0 / 289.5 = 1.2055267702936097$.
- Peak-memory ratio: $6.77 / 5.04 = 1.3432539682539681$.

## Appendix B. Archived Notebook and Result Discrepancy

The notebook's saved outputs show a different run from the JSON/CSV artifacts. For example, the notebook's displayed Base validation loss is 3.1999037388392857 and its test loss is 3.183615936774309, while the authoritative files contain 3.199965056335034 and 3.1836995344665024. The notebook's MTP validation loss is 3.2559731226474966 versus 3.255976166833921 in the files. The notebook's saved training times are 278.8 s and 333.4 s; the files contain 289.5 s and 349.0 s.

The result JSON/CSV files are treated as authoritative because they match the supplied reference values exactly, are internally consistent (`perplexity = exp(loss)`), and are the artifacts from which the comparison table was built. The notebook's saved outputs are retained as historical evidence but are not used for any headline number. This discrepancy is also documented in `reports/Notebook_Audit.md` and `reports/Experimental_Results.md`.
