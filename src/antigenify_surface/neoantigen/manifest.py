"""Freeze external inputs (MAF, HLA table, proteome) by version and content hash."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_inputs(paths: dict[str, Path], versions: dict[str, str]) -> dict[str, Any]:
    """Record each input's absolute path, version, and SHA-256."""

    inputs: dict[str, Any] = {}
    for name, path in paths.items():
        version = versions.get(name)
        if not isinstance(version, str) or not version:
            raise ValueError(f"input {name!r} requires a non-empty version string")
        p = Path(path)
        inputs[name] = {"path": str(p.resolve()), "version": version, "sha256": _sha256(p)}
    return {
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "inputs": inputs,
    }


def load_manifest(path: Path) -> dict[str, Any]:
    """Load a manifest and verify each recorded file still matches its hash."""

    manifest = json.loads(Path(path).read_text())
    for name, record in manifest["inputs"].items():
        actual = _sha256(Path(record["path"]))
        if actual != record["sha256"]:
            raise ValueError(f"input {name!r} hash mismatch: file changed since freeze")
    return manifest


__all__ = ["freeze_inputs", "load_manifest"]
