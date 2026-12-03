"""Shared pieces of the F3 pipeline: resumable cached fetching, candidate records, PII/rights markers.

Nothing here approves a document. A *candidate* is an acquired (and, if it carried no problem, extractable) document
that stays quarantined until a human ``ReviewDecision`` plus a signed rule admit it (ADR-0001/0006).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from rina.data.acquisition.fetcher import Acquirer
from rina.data.acquisition.sources import SourceRegistration
from rina.data.acquisition.store import AcquisitionRecord, RawStore

SEED = 20261203
GENAI_CUTOFF = (
    "2022-11-30"  # public release of ChatGPT; "pre-widespread-generative-AI" evidence boundary (a convention)
)
EXTRACTOR_PREFIX = "rina-f3-extract/0.1.0"

#: Third-party rights / permission markers; any hit quarantines the document for an individual human decision.
RIGHTS_MARKERS = re.compile(
    r"©|\(c\)\s*\d{4}|all rights reserved|reprinted (?:by|with) permission|(?:used|reproduced|adapted|reprinted|"
    r"modified|redrawn|republished) (?:from [^.]{0,80})?with(?:out)? (?:the )?(?:kind )?permission|"
    r"permission (?:was|has been) (?:obtained|granted)|courtesy of|copyright(?:ed)? (?:holder|permission|material)",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[ -.])?\(?\d{3}\)?[ -.]\d{3}[ -.]\d{4}(?!\d)")
_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_ORCID = re.compile(r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rank(seed: int, key: str) -> str:
    """Deterministic, PRNG-free ordering key (ADR-0006 step 3)."""
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[{now_utc()}] {msg}", file=sys.stderr, flush=True)


def pii_problems(text: str) -> list[str]:
    """Detected personal-data patterns. Detection only: text is never silently rewritten; hits quarantine the document."""
    out = []
    for name, rx in (("email", _EMAIL), ("phone", _PHONE), ("ssn_like", _SSN), ("orcid", _ORCID)):
        n = len(rx.findall(text))
        if n:
            out.append(f"pii_{name}({n})")
    return out


def rights_problems(text: str) -> list[str]:
    hits = sorted({h.lower() if isinstance(h, str) else str(h) for h in RIGHTS_MARKERS.findall(text)})
    return [f"third_party_rights_marker({'|'.join(h[:30] for h in hits[:4])})"] if hits else []


class Quarantined(Exception):
    def __init__(self, record: AcquisitionRecord) -> None:
        super().__init__(f"{record.url}: {record.reason}")
        self.record = record


class CachedFetcher:
    """Resumable fetch: a URL already archived in this store is read from disk, never re-requested."""

    def __init__(self, store: RawStore, source: SourceRegistration, acquirer: Acquirer | None = None) -> None:
        self.store, self.source = store, source
        self.acq = acquirer or Acquirer(store, source)
        self._index: dict[str, AcquisitionRecord] = {}
        self.network_requests = 0
        for r in store.records():
            if r.status == "archived" and r.source_id == source.source_id:
                self._index[r.url] = r

    def get(self, url: str) -> tuple[bytes, AcquisitionRecord]:
        rec = self._index.get(url)
        if rec is None:
            rec = self.acq.acquire(url)
            self.network_requests += 1
            if rec.status != "archived":
                raise Quarantined(rec)
            self._index[url] = rec
        return self.store.raw_path(rec.sha256).read_bytes(), rec


class CandidateLog:
    """Append-only, fsynced JSONL of candidate records; ``done`` lets a restarted run skip finished units."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done: set[str] = {c["unit_id"] for c in self.read()}

    def read(self) -> Iterator[dict]:
        if self.path.exists():
            with self.path.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        yield json.loads(line)

    def append(self, cand: dict) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(cand, sort_keys=True, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self.done.add(cand["unit_id"])


def write_text(extracted_dir: Path, text: str) -> str:
    """Content-addressed, write-once extracted text; returns its SHA-256."""
    data = text.encode("utf-8")
    digest = sha256_bytes(data)
    dest = Path(extracted_dir) / f"{digest}.txt"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
    return digest


@dataclass
class Candidate:
    unit_id: str
    source_id: str
    domain: str
    title: str
    canonical_url: str
    family_key: str
    publication_date: str = "unknown"
    author: str = "unknown"
    revision: str = "unknown"
    license_id: str = "unknown"
    language: str = "unknown"
    acquisition_method: str = ""
    attribution: str = ""
    rights_evidence: tuple[str, ...] = ()
    authorship_evidence: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()
    raw: dict | None = None  # url -> sha256
    raw_bytes: int = 0
    text_sha256: str | None = None
    text_chars: int = 0
    retrieval_date: str = ""
    extraction_version: str = EXTRACTOR_PREFIX
    stage: str = "acquired"  # acquired | prefetch_rejected
    notes: dict | None = None

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        for k in ("rights_evidence", "authorship_evidence", "problems"):
            d[k] = list(d[k])
        d["raw"] = d["raw"] or {}
        d["notes"] = d["notes"] or {}
        return d
