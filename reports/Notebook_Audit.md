# Notebook and Artifact Audit

**Scope:** audit the original `SELECTED.ipynb`, the backup ZIP, the extracted artifacts, and the two checkpoints before reconstructing the repository. The notebook is preserved unchanged; all repairs and annotations are external.

## 1. Sources inspected

| Artifact | Size | SHA-256 |
|---|---:|---|
| `SELECTED.ipynb` | 314,726 bytes | `8419f10e4af6a23e6f151680fb5ceb966b8f44a5af864b0a08e93c450a079fa7` |
| `MTP_Phase1_Backup.zip` | 927,652,753 bytes | `824188a41282bc9f1550d3c4b08ce696056c0988c9551b2a0310befd8f29b5be` |
| `MTP_Phase1_Draft_Paper.docx` | existing draft | audited for structure and claims |
| `MTP_Phase1_Draft_Paper.pdf` | existing draft | audited for structure and claims |

The working audit used `torch.load(..., map_location="cpu", weights_only=True)` for checkpoint inspection. All seven backup files were loaded or parsed only after the ZIP was tested.

## 2. Backup integrity

The ZIP contains exactly seven files, and the extracted directory contains exactly the same seven files with no extras or missing entries. Every size and SHA-256 matches between the ZIP entry and the extracted file.

| File | Bytes | SHA-256 |
|---|---:|---|
| `base_ntp.pt` | 497,815,217 | `0da713c727a6fda6694dfce2fdf7ffdf678694e28a3627dc1cc4e3544f74c686` |
| `standard_mtp.pt` | 500,177,951 | `c14906615674880e1322bd748cd6e80157069f6037c79b004e1f82143f0e7ef0` |
| `base_results.json` | 149 | `060306637777e4e665b210f4a6c81d9c078540a207cdb07644528470e25ea737` |
| `mtp_results.json` | 148 | `3f9d095e95cbcde335f34d9e0efaf4ae6051b8fd27903b10c3ce12c76cd17ce2` |
| `base_test_results.json` | 101 | `62c0e7990984db4887efb225513ca7986b88ed11e0b6e9ed6055398e261e26ec` |
| `mtp_test_results.json` | 101 | `13942f8441d745b32cea87d209b2a79ed6f223bb199db549aac4204bef590257` |
| `model_comparison.csv` | 375 | `cc224e72107e3158deae3196b0d9bcd2319454f3fd346ff428ae095434e60734` |

Result: **ZIP and extraction are byte-for-byte equivalent.** The backup does not contain `experiment_config.json` or `mtp_before_results.json`, even though the notebook references both.

## 3. Notebook structure

| Property | Value |
|---|---|
| nbformat | 4 |
| Total cells | 42 |
| Code-typed cells | 39 |
| Markdown cells | 3 |
| Cells with saved outputs | 35 |
| Empty cells | 2 (cell 26 code, cell 35 markdown) |
| Code-typed cells that do not parse as Python | 13 |

The 13 non-Python code cells are:

| Cells | Content |
|---|---|
| 12, 19 | Markdown prose stored with `cell_type: "code"` |
| 22, 27, 28, 29, 30, 31, 34, 36, 38, 39, 41 | Horizontal rules (`---`) |

The remaining 26 code cells parse as Python. Cell 32 is a Colab-specific `google.colab.drive` mount and cannot run outside Colab. The notebook's own final review (cell 40) says it has **37 cells**, which is stale; the file has 42.

This is a notebook-format defect, not a reason to edit the notebook. The repository preserves it exactly and documents the issue. `tests/test_notebook.py` verifies the hash, cell counts, and the known non-Python cell set.

## 4. Scientific implementation audit

### 4.1 Final model is cell 6, not cell 5

Cell 5 contains an earlier `GPT2MTP` whose extra head is `nn.Sequential(nn.Linear(d, d), nn.GELU())`. It has no residual connection and no zero initialisation.

Cell 6 replaces it with the final implementation:

```python
class ResidualHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, d)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, h):
        return h + F.gelu(self.fc(h))
```

The repository reconstructs cell 6. The obsolete cell-5 head is mentioned only in the audit and not used in any result or test.

### 4.2 Targets and loss

- Head 1 predicts offset `+1`; head 2 predicts offset `+2`.
- `build_mtp_targets` sets the last `i` positions of head `i` to `-100`.
- Padding `-100` values propagate through the shift.
- `mtp_loss` uses per-head mean cross-entropy with weights `[1.0, 0.5]`.
- `F.cross_entropy(..., ignore_index=-100)` skips invalid positions.
- The sanity check in cell 6 prints two heads, shape `[2, 256, 50257]`, loss `25.576`, and `125.03M` parameters.
- Cell 7 contains three inline tests: shifted targets, masking, and gradient flow. All three are reproduced as pytest tests.

### 4.3 Data and configuration

| Item | Notebook value |
|---|---|
| Dataset | `Salesforce/wikitext`, `wikitext-2-raw-v1` |
| Tokenizer | GPT-2 |
| Block size | 256 |
| Train / validation / test blocks | 9,486 / 980 / 1,123 |
| Batch size | 8 |
| Learning rate | 5e-5 |
| Optimizer | AdamW (only `lr` passed; other values are defaults) |
| Epochs | 1 |
| Precision | FP16 CUDA autocast |
| Seed | 42 |
| MTP heads | 2 |
| Loss weights | [1.0, 0.5] |
| Device | CUDA (GPU model not recorded) |

The reconstructed configuration files match these values. `configs/archived_reference.yaml` records the reference results separately from the runnable training configs.

### 4.4 Evaluation

- `evaluate` computes token-weighted loss (`reduction="sum"` divided by total target tokens), `exp(loss)` perplexity, and top-1 accuracy.
- `evaluate_mtp` uses only `outs[0]` (offset `+1`) for the headline metrics.
- The test evaluations in cells 17 and 18 use batch size 8.
- The notebook's baseline `evaluate` default is 16, but the archived test calls pass 8. The reconstruction uses 8 for consistency.

### 4.5 Gradient diagnostic

Cells 24 and 25 compute per-layer cosine similarity between the offset-`+1` and offset-`+2` gradients. Cell 25 uses five validation batches of size 2. The saved output reports:

| Layer | Mean cosine | Conflict batches | Rate |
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

Cell 24's single-batch check reports head losses `2.843501567840576` and `5.145580768585205`, a layer-11 cosine of `−0.217122`, and one conflicting layer out of twelve.

**Provenance caveat:** this table is a saved notebook output. The notebook's saved metric values differ from the archived JSON/CSV files, and no run identifier links the table to `standard_mtp.pt`. It is therefore excluded from the headline results and labelled exploratory.

## 5. Notebook outputs versus archived results

The notebook's saved outputs are from an earlier execution. They differ from the authoritative JSON/CSV artifacts:

| Quantity | Notebook saved output | Archived JSON/CSV |
|---|---:|---:|
| Base validation loss | 3.1999037388392857 | 3.199965056335034 |
| Base validation PPL | 24.53016878093547 | 24.531672955571043 |
| Base validation top-1 | 0.41121648659463783 | 0.4111924769907963 |
| Base test loss | 3.183615936774309 | 3.1836995344665024 |
| Base test PPL | 24.13386248782583 | 24.13588010736652 |
| Base test top-1 | 0.4155850051507691 | 0.4155116721666405 |
| MTP validation loss | 3.2559731226474966 | 3.255976166833921 |
| MTP validation PPL | 25.944849774417023 | 25.9449287554967 |
| MTP validation top-1 | 0.4062825130052021 | 0.40628651460584236 |
| MTP test loss | 3.239814408621864 | 3.239812584163786 |
| MTP test PPL | 25.52898334846008 | 25.528936771942675 |
| MTP test top-1 | 0.4104551883086271 | 0.4104237598868577 |
| Base training time | 278.8 s | 289.5 s |
| MTP training time | 333.4 s | 349.0 s |
| Base peak memory | 5.04 GB | 5.04 GB |
| MTP peak memory | 6.78 GB | 6.77 GB |

The notebook is also internally inconsistent across saved cells. For example, one saved comparison output shows Base training time `284.0 s` and peak memory `5.03 GB`, while cell 33 shows `278.8 s` and `5.04 GB`. The archived CSV contains `289.5 s` and `5.04 GB`.

**Decision:** the JSON/CSV artifacts are authoritative because they match the supplied reference values exactly, agree with each other, satisfy `perplexity = exp(loss)`, and generated the archived comparison table. The notebook outputs are retained in `results/notebook_saved_outputs.json` for auditability only. No headline number uses them.

## 6. Stale or unsupported notebook claims

| Location | Claim | Audit finding |
|---|---|---|
| Cell 12 | Time overhead "~19.6% (333.4 s vs. 278.8 s)" | Authoritative values give `(349.0−289.5)/289.5 = 20.55%`. |
| Cell 12 | Memory overhead "~34.5% (6.78 vs. 5.04 GB)" | Authoritative values give `(6.77−5.04)/5.04 = 34.33%`. |
| Cell 19 | References `experiment_config.json` and `mtp_before_results.json` | Neither file is in the backup. The notebook's saved output contains their contents, but they were not archived. |
| Cell 19 | Shows `MTP_Research.ipynb` in the repository tree | The actual notebook file is `SELECTED.ipynb`; the reconstructed copy is `notebooks/SELECTED_original.ipynb`. |
| Cell 23 | Expects `experiment_config.json` | Missing from the backup. The reconstructed configs are in `configs/`. |
| Cell 33 | Base test PPL `24.1339`, MTP test PPL `25.5290` | Authoritative values are `24.135880` and `25.528937`. |
| Cell 40 | "Total Cell Count: 37 cells" | The file has 42 cells. |
| Cell 40 | Lists old cell IDs and a reorganisation | The IDs do not correspond to the actual 42-cell file; the notebook was not modified. |

The notebook's `mtp_before_results.json` content is visible in a saved output (`loss 3.822337127233706`, `perplexity 45.710915803998304`, `top1_acc 0.338515406162465`), but the file itself is absent from the backup. It is not used as an authoritative result.

## 7. Checkpoint audit

Both checkpoints load with `weights_only=True`.

| Property | `base_ntp.pt` | `standard_mtp.pt` |
|---|---:|---:|
| Tensors | 149 | 151 |
| Total state-dict entries | 163,037,184 | 163,627,776 |
| Unique parameters | 124,439,808 | 125,030,400 |
| Dtypes | float32 | float32 |
| NaN tensors | 0 | 0 |
| Inf tensors | 0 | 0 |
| Key prefixes | `transformer.*`, `lm_head.*` | `backbone.*`, `lm_head.*`, `extra.0.*` |
| Tied embedding/lm-head | yes | yes |

The MTP-only keys are `extra.0.fc.weight` (`[768, 768]`) and `extra.0.fc.bias` (`[768]`). Their absolute sums after training are `3110.15625` and `3.890810966491699`, respectively, so the auxiliary head is non-zero and was updated.

After normalising the base keys from `transformer.*` to `backbone.*`, all 149 shared keys have matching shapes but **none are identical**; the maximum absolute difference is `0.05260157957673073`. This is consistent with two independent fine-tuning runs from the same pretrained initialisation, not a continuation of one checkpoint. It also means the MTP model did not simply copy the trained Base model.

The raw state-dict entry counts double-count the tied `50,257 × 768` embedding matrix. Unique parameter counts exclude that duplicate and are the correct comparison.

## 8. Actions taken

1. Preserved `SELECTED.ipynb` byte-for-byte as `notebooks/SELECTED_original.ipynb`.
2. Reconstructed the final cell-6 MTP model and the cell-4/3 baseline protocol in `models/` and `training/`.
3. Copied only the five small authoritative result files into `results/`; did not copy the 927 MB ZIP or the checkpoints.
4. Recorded checkpoint hashes and structural facts in `checkpoints/README.md` and `artifact_manifest.json`.
5. Recorded the notebook-output discrepancy in `results/notebook_saved_outputs.json`, this report, and the paper appendix.
6. Left the Phase 2 proposal clearly separated and unimplemented.
