"""Torch-free Foundation configuration. Authority: research/architecture.md (canonical F1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

SCHEDULES = ("interleaved", "single")
BACKENDS = ("chunk", "reference", "chunk_wy")
EXPERT_BACKENDS = ("loop", "grouped")
GATE_INITS = ("multiscale", "default")


@dataclass(frozen=True)
class FoundationConfig:
    vocab: int = 8192
    width: int = 256
    heads: int = 4
    experts: int = 8
    hidden: int = 512
    rank: int = 16
    loops: int = 2
    temporal_schedule: str = "interleaved"
    temporal_backend: str = "chunk"
    expert_backend: str = "loop"
    chunk_size: int = 64
    gate_init: str = "multiscale"
    embed_std: float | None = 0.02
    train_seq_len: int = 512

    def __post_init__(self):
        ints = (self.vocab, self.width, self.heads, self.experts, self.hidden, self.rank, self.loops)
        if min((*ints, self.chunk_size, self.train_seq_len)) <= 0:
            raise ValueError("dimensions must be positive")
        if self.width % self.heads or self.experts < 2 or self.rank > self.width:
            raise ValueError("invalid heads, experts or rank")
        if self.temporal_schedule not in SCHEDULES:
            raise ValueError(f"temporal_schedule must be one of {SCHEDULES}")
        if self.temporal_backend not in BACKENDS:
            raise ValueError(f"temporal_backend must be one of {BACKENDS}")
        if self.expert_backend not in EXPERT_BACKENDS:
            raise ValueError(f"expert_backend must be one of {EXPERT_BACKENDS}")
        if self.gate_init not in GATE_INITS:
            raise ValueError(f"gate_init must be one of {GATE_INITS}")
        if self.embed_std is not None and self.embed_std <= 0:
            raise ValueError("embed_std must be positive or None")

    @classmethod
    def f0(cls, **overrides) -> FoundationConfig:
        """The F0 control: one temporal pass, sequential oracle, torch-default initialisation."""
        base = {
            "temporal_schedule": "single",
            "temporal_backend": "reference",
            "gate_init": "default",
            "embed_std": None,
        }
        return cls(**{**base, **overrides})

    @classmethod
    def from_yaml(cls, path: str | Path) -> FoundationConfig:
        raw = yaml.safe_load(Path(path).read_text())
        raw.pop("status", None)
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def depth_states(self) -> int:
        """Number of independent temporal states per sequence."""
        return self.loops if self.temporal_schedule == "interleaved" else 1
