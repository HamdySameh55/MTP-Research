# Reproducibility and Verification Report

**Scope:** record what was actually executed while reconstructing the Phase 1 repository, what passed, what could not be repeated on the available hardware, and how to reproduce the archived experiment on a suitable GPU host.

**Bottom line:** the repository, notebook copy, archived result files, checkpoints, tests, figures, and paper were verified on a CPU-only Windows host. The original GPU training run was **not** repeated, so its timings, peak memory, and exact numerical metrics remain archived results rather than independently reproduced measurements.

## 1. Verification environment

| Item | Value |
|---|---|
| Date of verification | 2026-12-02 |
| Operating system | Windows 10.0.22631 (64-bit) |
| Python | 3.11.9 |
| PyTorch | 2.12.0+cpu |
| Transformers | 5.8.1 |
| Datasets | 4.8.5 |
| NumPy | 2.4.4 |
| pandas | 3.0.2 |
| PyYAML | 6.0.2 |
| CUDA available | No |
| GPU | None visible to PyTorch |
| System RAM | 7.3 GB total, approximately 2 GB free during verification |
| Checkpoint location | External Phase 1 backup (not committed) |
| Hugging Face cache | `E:\temp\opencode\hf-cache` |

The archived experiment used FP16 CUDA autocast. The CPU host cannot reproduce its speed, memory, or bit-level numerical behaviour. Tests therefore check correctness and contract compliance, not the archived metric values.

## 2. Test suite

All test commands were run from the repository root.

### 2.1 Fast suite without external checkpoints

```powershell
python -m pytest -q
```

Result: **36 passed, 6 skipped in 22.63 s**.

The six skips are the four optional checkpoint tests (no `MTP_CHECKPOINT_DIR`) and the two manifest tests (the manifest had not yet been generated at that point).

### 2.2 Optional checkpoint tests

```powershell
$env:MTP_CHECKPOINT_DIR = "C:\path\to\MTP_Phase1_Backup"
python -m pytest tests/test_checkpoints_optional.py -q
```

Result: **4 passed in 7.55 s**.

These tests load both archived checkpoints with `weights_only=True` and check key counts, tensor dtypes, finiteness, tied embeddings, and the non-zero auxiliary head.

### 2.3 Final full suite

```powershell
$env:MTP_CHECKPOINT_DIR = "C:\path\to\MTP_Phase1_Backup"
python -m pytest -q
```

Result: **42 passed** (23.63 s in the first full run; a repeat after the manifest was regenerated passed in 19.01 s).

This run included the optional checkpoint tests and both artifact-manifest tests. No test was skipped.

The suite covers:

- shifted MTP targets (`+1`, `+2`) and tail masking;
- per-head and weighted cross-entropy;
- model shapes, tied embeddings, zero-initialised residual head, and gradient flow;
- token-weighted loss, perplexity, and top-1 accuracy;
- WikiText block construction;
- one epoch of the shared training loop on a tiny CPU model;
- authoritative JSON/CSV consistency and derived percentages;
- notebook hash, cell counts, and parseable cells;
- artifact-manifest sizes and SHA-256 hashes;
- optional archived-checkpoint structure and finiteness.

## 3. Artifact verification

### 3.1 Manifest

```powershell
python scripts/build_manifest.py
python scripts/verify_artifacts.py
```

Final output:

```text
wrote ...\artifact_manifest.json with 70 artifacts and 2 external checkpoints
verified 70/70 tracked artifacts
OK
```

With `MTP_CHECKPOINT_DIR` set, the same script also verifies the two large checkpoints:

```text
verified 70/70 tracked artifacts
verified 2/2 external checkpoints
OK
```

The manifest excludes itself, `.git`, caches, logs, archives, and checkpoint files. The checkpoints are recorded separately by size and SHA-256.

### 3.2 Source files and archive

| Check | Result |
|---|---|
| Copied notebook hash equals source | Pass — `8419f10e4af6a23e6f151680fb5ceb966b8f44a5af864b0a08e93c450a079fa7` |
| Notebook size equals source | Pass — 314,726 bytes |
| Backup ZIP entry count | Pass — 7 files |
| ZIP versus extracted sizes | Pass — all equal |
| ZIP versus extracted SHA-256 | Pass — all equal |
| Extra or missing archive entries | None |

The archive-integrity evidence is recorded in `reports/audit/archive_integrity.json`.

### 3.3 Checkpoints

| Check | Base NTP | Standard MTP |
|---|---|---|
| Load with `weights_only=True` | Pass | Pass |
| State-dict tensors | 149 | 151 |
| Unique parameters | 124,439,808 | 125,030,400 |
| Dtypes | float32 | float32 |
| NaN / Inf tensors | None | None |
| Tied embeddings | Yes | Yes |
| Auxiliary head present | Not applicable | Yes, non-zero |
| SHA-256 | `0da713c7…74c686` | `c1490661…e7ef0` |

The 149 shared keys are not identical between the two checkpoints; all 149 differ, with a maximum absolute difference of `0.05260157957673073`. This is consistent with two independent fine-tuning runs from the same pretrained initialisation, not one run continuing the other. The checkpoint-integrity evidence is recorded in `reports/audit/checkpoint_integrity.json`.

### 3.4 Archived results

The four result JSON files match the supplied authoritative values exactly, and the CSV matches the JSON values. All satisfy `perplexity = exp(loss)` to the recorded precision. The tests in `tests/test_results.py` enforce these relationships.

## 4. Executed evaluations

Two single-batch CPU evaluations were run to confirm that the reconstructed checkpoint-loading and evaluation paths work on the archived artifacts. These are **smoke checks, not the archived full-split results**.

```powershell
python -m evaluation.evaluate_checkpoints `
  --kind base --checkpoint "...\base_ntp.pt" `
  --split validation --batch-size 8 --max-batches 1 --device cpu
```

Output:

```text
{'loss': 2.887657733992034, 'perplexity': 17.951213803124194, 'top1_acc': 0.46911764705882353}
```

```powershell
python -m evaluation.evaluate_checkpoints `
  --kind mtp --k 2 --checkpoint "...\standard_mtp.pt" `
  --split validation --batch-size 8 --max-batches 1 --device cpu
```

Output:

```text
{'loss': 2.9609743604473038, 'perplexity': 19.316784099408082, 'top1_acc': 0.46519607843137256}
```

The first validation batch also favours Base NTP, but one batch is not evidence for the paper's conclusions. The paper uses only the archived full-split values in `results/`.

The evaluation printed a Hugging Face unauthenticated-request warning and a tokeniser warning that the pre-chunked token stream exceeds 1,024 tokens; the data pipeline then slices it into 256-token blocks, so the warning does not affect the evaluated tensors.

## 5. Training smoke test: environment failure

A one-step CPU training smoke test was attempted:

```powershell
python -m training.train_base --config configs/base_ntp.yaml `
  --device cpu --max-steps 1 --max-eval-batches 1 --no-save
```

The process loaded WikiText-2 and the GPT-2 weights, then terminated without a Python traceback. Windows recorded an application crash in `torch\lib\c10.dll` with exception code `0xc0000005` (access violation). The same crash occurred on two attempts at the same stage. The host had only about 2 GB of free RAM and no GPU, so memory pressure is a plausible contributor, but the exact cause was not isolated.

Consequences:

- The full `training/train_base.py` entry point was **not** demonstrated end-to-end on this host.
- The shared training loop, optimiser construction, gradient scaler, loss computation, and parameter update are covered by `tests/test_training_loop.py` using a tiny GPT-2 configuration on CPU.
- Data loading, model construction, metrics, and checkpoint loading are covered by separate tests and the evaluation smoke checks above.
- No claim is made that the reconstructed training script reproduces the archived run on CPU. The intended reproduction path is a CUDA GPU with sufficient memory.

## 6. Paper build

The paper source is `reports/paper/MTP_Phase1_Paper.md`. The HTML and PDF were generated with:

```powershell
python scripts/build_paper.py
```

The script converts Markdown with Python-Markdown, renders mathematics with MathJax, and prints the HTML to PDF with headless Chrome or Edge. The resulting PDF is 13 A4 pages. Pages were inspected as images for layout, equation rendering, table overflow, and figure placement. The PDF and HTML are committed alongside the Markdown source.

## 7. What can and cannot be reproduced

### Verified on this host

- Repository structure and file integrity.
- Notebook preservation and structural audit.
- Archive integrity.
- Checkpoint loading, structure, finiteness, and tied weights.
- Result-file internal consistency and agreement with the supplied reference values.
- Model, objective, metric, data, and training-loop unit behaviour.
- Single-batch checkpoint evaluation.
- Figure generation from the archived results.
- Paper rendering.

### Not reproduced on this host

- Full one-epoch GPT-2 fine-tuning for either model.
- The archived validation and test metrics.
- Training time (289.5 s and 349.0 s).
- Peak GPU memory (5.04 GB and 6.77 GB).
- FP16 autocast numerical behaviour.
- The exploratory gradient diagnostic, which is transcribed from the notebook's saved output and was not recomputed from `standard_mtp.pt`.

The archived values remain the authoritative results. They are descriptive, from one run per model, and are not presented as a multi-seed estimate.

## 8. Full reproduction protocol

On a CUDA host with enough memory:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m training.train_base --config configs/base_ntp.yaml
python -m training.train_mtp  --config configs/standard_mtp.yaml
```

The scripts download WikiText-2 Raw and pretrained GPT-2 on first use, train for one epoch with the archived hyperparameters, evaluate validation and test splits, and write checkpoints and result files. Exact reproduction of the archived numbers additionally requires the same GPU model, CUDA/cuDNN versions, PyTorch version, and FP16 kernels; those details were not recorded in the original run, so bitwise reproduction is not expected.

To verify a downloaded copy of the archived artifacts instead:

```powershell
$env:MTP_CHECKPOINT_DIR = "C:\path\to\MTP_Phase1_Backup"
python scripts/verify_artifacts.py
python -m pytest -q
```

## 9. Residual risks

- The original GPU device and software stack are unknown, so the cost measurements are not portable.
- The notebook's saved outputs come from a different execution than the archived JSON/CSV files; the repository consistently uses the archived files and documents the discrepancy.
- The gradient diagnostic is exploratory, based on five small batches, and is not linked by a run identifier to the archived checkpoint.
- The training entry point could not be exercised end-to-end on the available CPU host because of the PyTorch crash described in Section 5.
- The paper's claims are limited to the observed one-epoch, single-seed, 256-token WikiText-2 setting.

---

## 10. Phase 2 reproduction (December 2026)

Sections 1–9 above document the Phase 1 audit. The Phase 2 / Phase 2b study (8 conditions × up to
3 seeds = 22 jobs) and both bonus benchmarks are reproduced as follows.

### 10.1 What was executed, and where

- **Everything Phase 2 ran on Kaggle** (2× NVIDIA T4, SM 7.5) inside
  `notebooks/PERSIST_MTP_Phase2.ipynb`, which installs its own dependencies and downloads
  WikiText-2 (`Salesforce/wikitext`) + GPT-2 at runtime. No local package installs were required
  anywhere in this repository's workflow.
- The submitted bonus ran in `notebooks/BONUS_Fast_Attention.ipynb` on the same Kaggle T4 class.
- Every job uploads its result JSON, checkpoint, and log to HF repo
  `AdhamAshraf/persist-mtp-checkpoints` under `v2/` immediately on completion, and a rerun resumes
  by skipping jobs whose JSON already exists there. This is how the hung Phase 2b session (see
  `PROJECT_REPORT.md` §8) recovered with zero data loss.
- Static validation only on non-GPU hosts: notebook structure checks, hand-computed unit tests
  (`tests/test_projection.py`, `tests/test_monitor.py`, CPU, no downloads), and md→PDF builds.

### 10.2 Reproduce the full study

On a free Kaggle GPU session (or Colab):

1. Upload/run `notebooks/PERSIST_MTP_Phase2.ipynb` top to bottom.
2. Defaults run the current seed (`SEEDS = [42]`); set `SEEDS = [42, 123, 7]` for the full
   multi-seed study. Jobs execute sequentially with per-job HF backup; already-completed jobs are
   skipped on resume.
3. Results land in `v2/job_results/*.json` (HF) and are summarised into
   `phase2_multiseed_summary.csv` + `phase2_comparison.png`.
4. Run `notebooks/BONUS_Fast_Attention.ipynb` for the submitted bonus; run the
   speculative-decoding cell of the main notebook for the documented negative bonus.

Runtime: ~5–8 min per bonus notebook run; ~2.5 h per seed for the 8-condition study on 2× T4.

### 10.3 Verify the archived results without a GPU

- Compare `results/` and the CSVs against HF `AdhamAshraf/persist-mtp-checkpoints/v2/`.
- Paired per-seed deltas (Section 10.4 of `Experimental_Results.md`) are recomputable directly
  from the 22 result JSONs with any small script — no model or data needed.
- Both bonus JSONs (`phase2_bonus_inference.json`, `phase2_bonus_fast_attention.json`) contain the
  full per-prompt records; the headline tables are arithmetic on those files.

### 10.4 Phase 2 residual risks

- Phase 2 ran in FP32 (Phase 1 used FP16 autocast); cross-phase wall-clock/memory numbers are
  therefore not directly comparable — comparisons are only made within Phase 2.
- Cost figures are T4-specific and single-session; no multi-hardware replication.
- C (immediate PCGrad) ran at one seed only.
- Bitwise reproduction of any run requires the same GPU model, CUDA, and PyTorch versions; Kaggle
  images change over time, so exact re-runs are not expected — statistical reproduction (paired
  deltas within the reported spreads) is the target.
