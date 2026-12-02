# Results

This directory contains the small, text-only result artifacts. The large checkpoints are documented in `../checkpoints/README.md` and are not tracked.

## Authoritative files

These files are the source of truth for every headline number in the paper and README:

| File | Contents |
|---|---|
| `base_results.json` | Base NTP validation loss, perplexity, accuracy, training time, peak memory |
| `mtp_results.json` | Standard MTP validation metrics and cost |
| `base_test_results.json` | Base NTP test metrics |
| `mtp_test_results.json` | Standard MTP test metrics |
| `model_comparison.csv` | Combined validation/test/cost table |

They match the supplied reference values exactly, satisfy `perplexity = exp(loss)`, and are covered by `tests/test_results.py`.

## Historical notebook output (not authoritative)

`notebook_saved_outputs.json` transcribes the values displayed in the original notebook's saved cell outputs. That execution differs slightly from the archived JSON/CSV files. It is retained for auditability, but it is **not** used for any headline number. The authoritative files match the supplied reference values; the notebook's saved output does not.

Examples of the discrepancy:

| Quantity | Notebook saved output | Archived JSON |
|---|---:|---:|
| Base validation loss | 3.1999037388392857 | 3.199965056335034 |
| Base test loss | 3.183615936774309 | 3.1836995344665024 |
| MTP validation loss | 3.2559731226474966 | 3.255976166833921 |
| Base training time (s) | 278.8 | 289.5 |
| MTP training time (s) | 333.4 | 349.0 |

See `../reports/Notebook_Audit.md` for the full table and explanation.

## Exploratory gradient diagnostic

`gradient_diagnostics_notebook.json` transcribes the twelve-layer cosine-similarity table from the notebook's saved display output. It is labelled **exploratory** because:

- it comes from a saved notebook output, not a recomputation from the archived checkpoint;
- the notebook does not record a run identifier tying the table to `standard_mtp.pt`;
- it uses five validation batches of size 2 and no training intervention.

Do not cite it as a property of the archived checkpoint or as evidence of causation. `evaluation/gradient_diagnostics.py` can recompute the diagnostic if the checkpoint and GPU/CPU resources are available.

## Verification

```bash
python -m pytest tests/test_results.py -q
python scripts/verify_artifacts.py
```

The second command checks sizes and SHA-256 values recorded in `../artifact_manifest.json`.
