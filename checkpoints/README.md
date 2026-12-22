# Checkpoints

The two Phase 1 checkpoints are **not tracked by Git** because each is roughly 475 MiB, well above GitHub's 100 MB per-file limit. They remain in the external Phase 1 backup and can be validated or evaluated in place.

## Expected files

| File | Size (bytes) | Size (MiB) | SHA-256 |
|---|---:|---:|---|
| `base_ntp.pt` | 497,815,217 | 474.75 | `0da713c727a6fda6694dfce2fdf7ffdf678694e28a3627dc1cc4e3544f74c686` |
| `standard_mtp.pt` | 500,177,951 | 477.01 | `c14906615674880e1322bd748cd6e80157069f6037c79b004e1f82143f0e7ef0` |

The sizes in the original notebook are quoted in MiB (474.75 MB and 477.01 MB), so they are consistent with the byte counts once the unit is clarified.

## State-dict structure

Both files contain plain PyTorch state dictionaries, not wrapper objects.

| Checkpoint | Tensors | Key prefixes | Unique parameters |
|---|---:|---|---:|
| `base_ntp.pt` | 149 | `transformer.*`, `lm_head.*` | 124,439,808 |
| `standard_mtp.pt` | 151 | `backbone.*`, `lm_head.*`, `extra.0.*` | 125,030,400 |

The difference is the auxiliary residual head (`extra.0.fc.weight`, `extra.0.fc.bias`), which contains 590,592 parameters. The token embedding (`wte.weight`) is tied to `lm_head.weight` in both checkpoints. The naive sum over state-dict tensor entries is larger because the tied matrix is stored twice; use the unique parameter counts for comparisons.

All tensors are `torch.float32` and contain no NaN or infinite values. The auxiliary head weights are non-zero after training, confirming that the auxiliary head was updated. See `reports/Notebook_Audit.md` for the audit.

## Safe loading

Load only trusted files and use the restricted loader:

```python
import torch

state_dict = torch.load("base_ntp.pt", map_location="cpu", weights_only=True)
```

For the MTP checkpoint, use `models.mtp_model.GPT2MTP`; for the baseline, use `models.base_ntp.BaseNTP`. Both wrappers reproduce the archived key prefixes. The evaluation CLI handles this automatically:

```bash
python -m evaluation.evaluate_checkpoints \
  --kind mtp --k 2 \
  --checkpoint /path/to/standard_mtp.pt \
  --split validation
```

To run the optional checkpoint tests:

```powershell
$env:MTP_CHECKPOINT_DIR = "C:\path\to\MTP_Phase1_Backup"
python -m pytest tests/test_checkpoints_optional.py -q
```

If `MTP_CHECKPOINT_DIR` is not set, those tests are skipped so a fresh clone can run the fast suite without the large files.

## Do not

- do not commit the checkpoints;
- do not replace them with silently re-saved versions without updating the hashes;
- do not load untrusted pickle files with `weights_only=False`;
- do not treat the raw state-dict entry counts (163M) as unique parameter counts.
