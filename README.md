# AIE417 MTP Research — Phase 1

**Author:** AIE417 Project Team

This repository contains the audited, reproducible Phase 1 study of **standard multi-token prediction (MTP)** for a GPT-2 causal language model on WikiText-2 Raw. It reconstructs the final notebook implementation, preserves the original notebook unchanged, verifies the archived checkpoints and result files, and reports a controlled comparison against a next-token prediction (NTP) baseline.

> **Scope:** Phase 1 is complete. The Phase 2 proposal **PERSIST-MTP** is documented in `docs/phase2_proposal.md` and Section 9 of the paper. It was **not implemented, trained, or evaluated** in this work.

## Headline result

On the archived run, Base NTP outperforms the two-head standard MTP model on the primary next-token objective, while MTP costs more time and memory.

| Metric | Base NTP | Standard MTP | MTP − Base |
|---|---:|---:|---:|
| Validation loss | 3.199965 | 3.255976 | +0.056011 (+1.75%) |
| Validation perplexity | 24.531673 | 25.944929 | +1.413256 (+5.76%) |
| Validation top-1 accuracy | 41.1192% | 40.6287% | −0.4906 pp |
| Test loss | 3.183700 | 3.239813 | +0.056113 (+1.76%) |
| Test perplexity | 24.135880 | 25.528937 | +1.393057 (+5.77%) |
| Test top-1 accuracy | 41.5512% | 41.0424% | −0.5088 pp |
| Training time | 289.5 s | 349.0 s | +59.5 s (+20.55%) |
| Peak GPU memory | 5.04 GB | 6.77 GB | +1.73 GB (+34.33%) |
| Unique parameters | 124,439,808 | 125,030,400 | +590,592 (+0.47%) |

These are descriptive results from one run per model. The paper explains why the evidence is not sufficient for a general claim that MTP is ineffective. The full paper is available as [PDF](reports/paper/MTP_Phase1_Paper.pdf) and [HTML](reports/paper/MTP_Phase1_Paper.html); the source is [Markdown](reports/paper/MTP_Phase1_Paper.md).

## What is in this repository

```text
MTP-Research/
├── README.md
├── LICENSE
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── .gitignore
├── .gitattributes
├── artifact_manifest.json
├── configs/
│   ├── base_ntp.yaml
│   ├── standard_mtp.yaml
│   ├── evaluation.yaml
│   └── archived_reference.yaml
├── data/
│   ├── README.md
│   └── wikitext.py
├── models/
│   ├── base_ntp.py
│   ├── mtp_model.py
│   └── objectives.py
├── training/
│   ├── common.py
│   ├── train_base.py
│   └── train_mtp.py
├── evaluation/
│   ├── metrics.py
│   ├── evaluate_checkpoints.py
│   └── gradient_diagnostics.py
├── tests/
│   ├── conftest.py
│   ├── test_objectives.py
│   ├── test_models.py
│   ├── test_metrics.py
│   ├── test_data.py
│   ├── test_results.py
│   ├── test_configs.py
│   ├── test_notebook.py
│   ├── test_training_loop.py
│   ├── test_manifest.py
│   └── test_checkpoints_optional.py
├── notebooks/
│   └── SELECTED_original.ipynb
├── checkpoints/
│   └── README.md
├── results/
│   ├── README.md
│   ├── base_results.json
│   ├── mtp_results.json
│   ├── base_test_results.json
│   ├── mtp_test_results.json
│   ├── model_comparison.csv
│   ├── gradient_diagnostics_notebook.json
│   └── notebook_saved_outputs.json
├── reports/
│   ├── Notebook_Audit.md
│   ├── Experimental_Results.md
│   ├── Reproducibility.md
│   ├── audit/
│   ├── figures/
│   └── paper/
├── docs/
│   ├── architecture.md
│   ├── training.md
│   ├── evaluation.md
│   └── phase2_proposal.md
└── scripts/
    ├── build_paper.py
    ├── make_figures.py
    ├── build_manifest.py
    └── verify_artifacts.py
```

## Quick start

Python 3.10+ is required. The code was verified with Python 3.11.9 on Windows, CPU-only PyTorch 2.12.0. The archived GPU run was not repeated; see [Reproducibility](reports/Reproducibility.md).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

The fast test suite does not download WikiText-2 or the GPT-2 checkpoint. To validate the large archived checkpoints, point `MTP_CHECKPOINT_DIR` at the folder that contains `base_ntp.pt` and `standard_mtp.pt`:

```powershell
$env:MTP_CHECKPOINT_DIR = "C:\path\to\MTP_Phase1_Backup"
python -m pytest tests/test_checkpoints_optional.py -q
```

To verify every recorded artifact fingerprint:

```bash
python scripts/verify_artifacts.py
```

## Reproducing the training runs

The scripts recreate the final notebook logic, not the obsolete earlier MTP variant. They require a CUDA GPU for the archived FP16 configuration and will download WikiText-2 and pretrained GPT-2 on first use.

```bash
python -m training.train_base --config configs/base_ntp.yaml
python -m training.train_mtp  --config configs/standard_mtp.yaml
```

Evaluation of the archived checkpoints:

```bash
python -m evaluation.evaluate_checkpoints \
  --kind base --checkpoint checkpoints/base_ntp.pt --split test

python -m evaluation.evaluate_checkpoints \
  --kind mtp --k 2 --checkpoint checkpoints/standard_mtp.pt --split test
```

The exploratory gradient diagnostic is available in `evaluation/gradient_diagnostics.py`. It is not part of the training objective and is not a causal analysis.

## Results provenance — important

The archived JSON/CSV files are authoritative:

- `results/base_results.json`
- `results/mtp_results.json`
- `results/base_test_results.json`
- `results/mtp_test_results.json`
- `results/model_comparison.csv`

They match the supplied reference values exactly, are mutually consistent, and satisfy `perplexity = exp(loss)`. The notebook's **saved outputs** are from an earlier execution and differ slightly. For example, the notebook displays a Base validation loss of `3.1999037388392857` and a training time of `278.8 s`, while the archived file contains `3.199965056335034` and `289.5 s`. The notebook's saved values are preserved in `results/notebook_saved_outputs.json` as historical evidence, but no headline number uses them. See [Notebook Audit](reports/Notebook_Audit.md) for the full discrepancy table.

The original notebook is copied byte-for-byte to `notebooks/SELECTED_original.ipynb` (SHA-256 `8419f10e4af6a23e6f151680fb5ceb966b8f44a5af864b0a08e93c450a079fa7`). It contains 42 cells, including 13 code-typed cells that do not parse as Python (two markdown-prose cells and eleven horizontal rules). Those defects are documented, not silently repaired.

## Checkpoints and data

The two checkpoints are **not** committed because they are roughly 475 MiB each. Their exact sizes and SHA-256 hashes are recorded in [checkpoints/README.md](checkpoints/README.md) and `artifact_manifest.json`. They load safely with `torch.load(..., weights_only=True)`.

WikiText-2 Raw is downloaded at runtime through the Hugging Face `datasets` library (`Salesforce/wikitext`, `wikitext-2-raw-v1`). No raw dataset files are stored in this repository. See [data/README.md](data/README.md) for license and attribution.

## Tests and evidence

The repository includes unit tests for:

- shifted MTP targets and tail masking;
- per-head and weighted cross-entropy;
- GPT-2 / MTP model shapes, tied weights, zero-initialised residual head, and gradient flow;
- token-weighted evaluation metrics;
- WikiText block construction;
- the shared training loop on a tiny CPU model;
- authoritative result-file consistency and derived percentages;
- notebook integrity (hash, cell counts, parseable cells);
- artifact-manifest size and hash consistency;
- optional checkpoint key counts, finiteness, tied embeddings, and non-zero auxiliary weights.

Actual test output and the verification environment are recorded in [reports/Reproducibility.md](reports/Reproducibility.md).

## Phase 1 vs. Phase 2

**Phase 1 (this repository):** a two-head standard MTP model, a matched Base NTP baseline, one-epoch WikiText-2 training, primary-head evaluation, artifact audit, and an exploratory gradient diagnostic.

**Phase 2 (proposal only):** PERSIST-MTP, a persistence-aware selective gradient-projection extension. It is described in [docs/phase2_proposal.md](docs/phase2_proposal.md) and Section 9 of the paper. No Phase 2 code or result is claimed.

## License and citation

Code and documentation are released under the MIT License; see [LICENSE](LICENSE). WikiText-2 retains its own CC BY-SA 3.0 / GFDL terms, and GPT-2 retains its upstream terms. The paper cites the original MTP, PCGrad, CAGrad, GradNorm, WikiText, GPT-2, Transformer, and AdamW work.

If you reference this repository, cite it as:

```bibtex
@misc{aie417mtp2026,
  title        = {Standard Multi-Token Prediction at Small Scale: A Controlled One-Epoch Study on WikiText-2},
  author       = {{AIE417 Project Team}},
  year         = {2026},
  howpublished = {\url{https://github.com/HamdySameh55/MTP-Research}},
  note         = {AIE417 MTP Project, Phase 1}
}
```
