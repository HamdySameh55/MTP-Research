"""Verify repository artifacts against ``artifact_manifest.json``.

Examples::

    python scripts/verify_artifacts.py
    $env:MTP_CHECKPOINT_DIR = "C:\\path\\to\\MTP_Phase1_Backup"
    python scripts/verify_artifacts.py

Exit code 0 means every present artifact matches its recorded size and SHA-256.
External checkpoints are checked only when ``MTP_CHECKPOINT_DIR`` is set.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "artifact_manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    if not MANIFEST.is_file():
        print(f"missing manifest: {MANIFEST}")
        return 1
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    failures = 0
    checked = 0
    for entry in manifest["artifacts"]:
        path = ROOT / entry["path"]
        if not path.is_file():
            print(f"MISSING {entry['path']}")
            failures += 1
            continue
        size = path.stat().st_size
        if size != entry["size_bytes"]:
            print(f"SIZE MISMATCH {entry['path']}: {size} != {entry['size_bytes']}")
            failures += 1
            continue
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            print(f"HASH MISMATCH {entry['path']}: {digest} != {entry['sha256']}")
            failures += 1
            continue
        checked += 1

    checkpoint_dir = os.environ.get("MTP_CHECKPOINT_DIR")
    checkpoint_checked = 0
    if checkpoint_dir:
        for entry in manifest["checkpoints"]:
            path = Path(checkpoint_dir) / entry["file"]
            if not path.is_file():
                print(f"CHECKPOINT MISSING {path}")
                failures += 1
                continue
            if path.stat().st_size != entry["size_bytes"]:
                print(f"CHECKPOINT SIZE MISMATCH {entry['file']}")
                failures += 1
                continue
            if sha256_file(path) != entry["sha256"]:
                print(f"CHECKPOINT HASH MISMATCH {entry['file']}")
                failures += 1
                continue
            checkpoint_checked += 1
    else:
        print("MTP_CHECKPOINT_DIR not set; external checkpoints skipped")

    print(f"verified {checked}/{len(manifest['artifacts'])} tracked artifacts")
    if checkpoint_dir:
        print(f"verified {checkpoint_checked}/{len(manifest['checkpoints'])} external checkpoints")
    if failures:
        print(f"FAILED: {failures} problem(s)")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
