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
