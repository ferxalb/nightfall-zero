"""Explicit source allowlist. Registration is a human decision, never automatic."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class SourceRegistration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    description: str
    allowed_hosts: tuple[str, ...] = Field(min_length=1)
    allowed_content_types: tuple[str, ...] = Field(min_length=1)
    # License is a *hint*; per-document rights must still be evidenced by a human.
    license_hint: str = "unknown"
    rights_policy_url: str  # where the reuse terms were read; required
    robots_reviewed: bool  # a human confirmed robots/ToS permit this access
    max_bytes: int = Field(gt=0, le=512 * 1024 * 1024)
    min_interval_seconds: float = Field(ge=1.0)  # per-host politeness floor
    registered_by: str
    registered_on: str


class SourceRegistry:
    def __init__(self, sources: list[SourceRegistration]) -> None:
        ids = [s.source_id for s in sources]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate source_id in registry")
        self._by_id = {s.source_id: s for s in sources}

    @classmethod
    def load(cls, path: Path) -> SourceRegistry:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls([SourceRegistration.model_validate(s) for s in data.get("sources", [])])

    def get(self, source_id: str) -> SourceRegistration:
        try:
            src = self._by_id[source_id]
        except KeyError:
            raise KeyError(f"source {source_id!r} is not registered") from None
        if not src.robots_reviewed:
            raise PermissionError(f"source {source_id!r} has no recorded robots/terms review")
        return src

    def __len__(self) -> int:
        return len(self._by_id)
