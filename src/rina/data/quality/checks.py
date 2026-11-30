"""Transparent quality checks.

Objective ``failures`` are mechanical and block admission. ``flags`` are
heuristics that route a document to a human; they never approve anything.
There is deliberately no aggregate score. Thresholds are documented defaults,
not scientifically optimised values.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[ -.])?\(?\d{3}\)?[ -.]\d{3}[ -.]\d{4}(?!\d)")
_STOPWORDS = frozenset("the of and to in is that for it as with was on are by this be or from at an".split())


@dataclass(frozen=True)
class QualityConfig:
    min_chars: int = 500
    max_control_ratio: float = 0.001
    max_replacement_chars: int = 0
    min_alpha_ratio: float = 0.5  # letters / non-space chars; code/math may legitimately be lower
    min_english_stopword_ratio: float = 0.15  # crude: stopwords / words
    max_duplicate_line_ratio: float = 0.3
    min_extracted_to_raw_ratio: float = 0.05


@dataclass(frozen=True)
class QualityReport:
    failures: tuple[str, ...] = ()  # objective: block admission
    flags: tuple[str, ...] = ()  # heuristic: require human attention
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def passes_objective_checks(self) -> bool:
        return not self.failures


def assess(text: str, raw_size: int, cfg: QualityConfig = QualityConfig()) -> QualityReport:
    failures: list[str] = []
    flags: list[str] = []
    n = len(text)
    if n < cfg.min_chars:
        failures.append(f"too_short({n}<{cfg.min_chars})")
    controls = sum(1 for c in text if unicodedata.category(c) == "Cc" and c not in "\n\t")
    if n and controls / n > cfg.max_control_ratio:
        failures.append("control_characters")
    repl = text.count("�")
    if repl > cfg.max_replacement_chars:
        failures.append(f"replacement_characters({repl})")
    nonspace = [c for c in text if not c.isspace()]
    alpha = sum(c.isalpha() for c in nonspace) / len(nonspace) if nonspace else 0.0
    words = re.findall(r"[A-Za-z']+", text.lower())
    stop = sum(w in _STOPWORDS for w in words) / len(words) if words else 0.0
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    dup = 1 - len(set(lines)) / len(lines) if lines else 0.0
    ratio = n / raw_size if raw_size else 0.0
    if alpha < cfg.min_alpha_ratio:
        flags.append(f"low_alpha_ratio({alpha:.2f})")
    if stop < cfg.min_english_stopword_ratio:
        flags.append(f"low_english_stopword_ratio({stop:.2f})")
    if dup > cfg.max_duplicate_line_ratio:
        flags.append(f"repeated_lines({dup:.2f})")
    if ratio < cfg.min_extracted_to_raw_ratio:
        flags.append(f"low_extraction_yield({ratio:.3f})")
    if _EMAIL.search(text):
        flags.append("possible_email_address")
    if _PHONE.search(text):
        flags.append("possible_phone_number")
    metrics = {
        "chars": float(n),
        "alpha_ratio": alpha,
        "stopword_ratio": stop,
        "duplicate_line_ratio": dup,
        "extraction_yield": ratio,
    }
    return QualityReport(tuple(failures), tuple(flags), metrics)


class ReviewDecision(BaseModel):
    """A human decision. Rejections must carry an explicit reason."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str
    decision: str  # "approve" | "reject"
    reviewer: str
    reason: str
    evidence: list[str]
    decided_at: str


class ReviewQueue:
    """Append-only JSONL queue + decision log (``queue.jsonl``, ``decisions.jsonl``)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.queue_path = self.root / "queue.jsonl"
        self.decisions_path = self.root / "decisions.jsonl"

    def enqueue(self, document_id: str, report: QualityReport) -> None:
        entry = {"document_id": document_id, **asdict(report)}
        with open(self.queue_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")

    def decide(self, decision: ReviewDecision) -> None:
        if decision.decision not in {"approve", "reject"}:
            raise ValueError("decision must be 'approve' or 'reject'")
        if not decision.reviewer.strip() or not decision.reason.strip():
            raise ValueError("reviewer and reason are required")
        if decision.decision == "approve" and not decision.evidence:
            raise ValueError("approval requires review evidence")
        with open(self.decisions_path, "a", encoding="utf-8") as fh:
            fh.write(decision.model_dump_json() + "\n")

    def pending(self) -> list[str]:
        decided = set()
        if self.decisions_path.exists():
            decided = {json.loads(ln)["document_id"] for ln in self.decisions_path.read_text().splitlines() if ln}
        queued: list[str] = []
        if self.queue_path.exists():
            queued = [json.loads(ln)["document_id"] for ln in self.queue_path.read_text().splitlines() if ln]
        return [d for d in dict.fromkeys(queued) if d not in decided]


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def filter_impact(before: list[str], after: list[str], reasons: Counter[str]) -> dict[str, object]:
    """Record the effect of one filtering step on corpus size (auditable)."""
    return {
        "docs_before": len(before),
        "docs_after": len(after),
        "chars_before": sum(map(len, before)),
        "chars_after": sum(map(len, after)),
        "removed_by_reason": dict(sorted(reasons.items())),
    }
