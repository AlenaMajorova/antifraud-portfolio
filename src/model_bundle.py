"""Integrity checks for a portable export of an MLflow registered model."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


def file_hashes(directory: Path) -> dict[str, str]:
    """Hash every regular file in the bundle, excluding no model artifacts."""
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("Missing or invalid bundle model directory")
    hashes = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlinks are not allowed in the model bundle")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("Unsupported file in the model bundle")
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[path.relative_to(directory).as_posix()] = digest.hexdigest()
    if "MLmodel" not in hashes:
        raise ValueError("Model bundle is missing MLmodel")
    return hashes


def verify_bundle(root: Path, name: str, version: str) -> tuple[Path, dict]:
    """Verify manifest identity and actual bytes before executing model code.

    Checksums detect accidental corruption or file drift, not a malicious party
    that can rewrite both the model and the manifest. Only use trusted exports.
    """
    folder = Path(root)
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError("Missing model bundle manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("format_version") != 1 or manifest.get("model_name") != name
            or manifest.get("model_version") != version):
        raise ValueError("Bundle does not match the requested model name and version")
    if not re.fullmatch(r"[0-9a-f]{64}", manifest.get("fingerprint", "")):
        raise ValueError("Missing or invalid model fingerprint")
    expected = manifest.get("files")
    path = folder / "model"
    if not isinstance(expected, dict) or file_hashes(path) != expected:
        raise ValueError("Model bundle checksum verification failed")
    return path, manifest
