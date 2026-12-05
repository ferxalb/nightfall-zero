"""Checkpoint artifact hashing and inventory helpers (stdlib only)."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: str | Path, value: dict[str, Any]) -> None:
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"stage artifact is append-only: {destination}")
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if destination.exists():
            raise FileExistsError(f"stage artifact is append-only: {destination}")
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)


def communication_integrity(directory: str | Path, *, stage: str, binding: dict[str, Any]) -> dict[str, Any]:
    """Inventory every append-only checkpoint and adjacent manifest for a completed B/C stage."""
    if stage not in {"B-dialogue", "C-instruction"}:
        raise ValueError("stage must be B-dialogue or C-instruction")
    root = Path(directory)
    checkpoints = sorted(root.glob("*.pt"))
    if not checkpoints:
        raise ValueError("communication stage has no checkpoints to inventory")
    checkpoint_names = {f"{checkpoint.name}.manifest.json" for checkpoint in checkpoints}
    actual_manifests = {path.name for path in root.glob("*.pt.manifest.json")}
    missing_manifests = checkpoint_names - actual_manifests
    orphan_manifests = actual_manifests - checkpoint_names
    if missing_manifests:
        raise FileNotFoundError(f"checkpoint manifests are missing: {sorted(missing_manifests)}")
    if orphan_manifests:
        raise ValueError("checkpoint files and per-checkpoint manifests are not a one-to-one set")
    files = {}
    checkpoint_manifests = {}
    for checkpoint in checkpoints:
        manifest_path = checkpoint.with_name(f"{checkpoint.name}.manifest.json")
        if not manifest_path.is_file():
            raise FileNotFoundError(f"checkpoint manifest is missing: {manifest_path.name}")
        checkpoint_sha256 = file_sha256(checkpoint)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("stage") != stage
            or manifest.get("checkpoint") != checkpoint.name
            or manifest.get("checkpoint_sha256") != checkpoint_sha256
            or manifest.get("binding") != binding
        ):
            raise ValueError(f"checkpoint manifest does not match {checkpoint.name}")
        files[checkpoint.name] = {"sha256": checkpoint_sha256, "bytes": checkpoint.stat().st_size}
        checkpoint_manifests[manifest_path.name] = {
            "sha256": file_sha256(manifest_path),
            "bytes": manifest_path.stat().st_size,
        }
    return {
        "schema": "rina-genesis27m-checkpoint-integrity-v1",
        "stage": stage,
        "files": files,
        "checkpoint_manifests": checkpoint_manifests,
        "binding": binding,
    }
