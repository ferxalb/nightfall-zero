"""Storage inventory with explicit limits. Capacity is unconfirmed: limit must be set."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

#: Persistent storage categories (one Modal Volume each; see app.py).
VOLUME_CATEGORIES = (
    "raw",
    "quarantine",
    "curated",
    "snapshots",
    "tokenizers",
    "checkpoints",
    "metrics",
    "artifacts",
)


@dataclass(frozen=True)
class Usage:
    category: str
    bytes: int
    files: int


def inventory(root: Path, limit_bytes: int | None) -> tuple[list[Usage], list[str]]:
    """Return per-category usage and violations. ``limit_bytes=None`` is itself a violation."""
    usages: list[Usage] = []
    for cat in VOLUME_CATEGORIES:
        d = Path(root) / cat
        sizes = [p.stat().st_size for p in d.rglob("*") if p.is_file()] if d.is_dir() else []
        usages.append(Usage(cat, sum(sizes), len(sizes)))
    problems: list[str] = []
    total = sum(u.bytes for u in usages)
    if limit_bytes is None:
        problems.append("storage limit is not configured (capacity unconfirmed)")
    elif total > limit_bytes:
        problems.append(f"total usage {total} exceeds limit {limit_bytes}")
    return usages, problems
