"""Build ``artifact_manifest.json`` for the tracked Phase 1 artifacts.

The manifest records:

* every small repository file needed to verify the reconstructed package;
* the two large external checkpoints, which are not tracked by Git.

Run from the repository root after the paper and figures are final::

    python scripts/build_manifest.py
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "artifact_manifest.json"

EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "env", ".ipynb_checkpoints", "build", "dist"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".log", ".zip", ".pt", ".pth"}
EXCLUDED_NAMES = {"artifact_manifest.json"}

CHECKPOINTS = [
    {
        "file": "base_ntp.pt",
        "size_bytes": 497_815_217,
        "sha256": "0da713c727a6fda6694dfce2fdf7ffdf678694e28a3627dc1cc4e3544f74c686",
        "tracked": False,
    },
    {
        "file": "standard_mtp.pt",
        "size_bytes": 500_177_951,
        "sha256": "c14906615674880e1322bd748cd6e80157069f6037c79b004e1f82143f0e7ef0",
        "tracked": False,
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_artifacts() -> list[Path]:
    files: list[Path] = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if any(part in EXCLUDED_DIRS for part in relative.parts):
            continue
        if path.suffix.lower() in EXCLUDED_SUFFIXES:
            continue
        if path.name in EXCLUDED_NAMES:
            continue
        files.append(relative)
    return files


def main() -> None:
    artifacts = [
        {
            "path": relative.as_posix(),
            "size_bytes": (ROOT / relative).stat().st_size,
            "sha256": sha256_file(ROOT / relative),
        }
        for relative in iter_artifacts()
    ]
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generated_by": "scripts/build_manifest.py",
        "repository": "https://github.com/HamdySameh55/MTP-Research",
        "phase": "AIE417 MTP Phase 1",
        "artifacts": artifacts,
        "checkpoints": CHECKPOINTS,
        "notes": [
            "Checkpoints are intentionally not tracked; they remain in the external Phase 1 backup.",
            "The manifest excludes itself, Git metadata, caches, logs, archives, and model checkpoint files.",
        ],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {MANIFEST} with {len(artifacts)} artifacts and {len(CHECKPOINTS)} external checkpoints")


if __name__ == "__main__":
    main()
