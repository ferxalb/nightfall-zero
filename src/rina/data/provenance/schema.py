"""Strict provenance schema and fail-closed corpus admission (schema v2).

Unknown information is represented explicitly (``UNKNOWN`` / empty evidence
lists), never invented. ``admission_violations`` is the single gate that a
record must pass before it may enter a frozen snapshot.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION = 2
UNKNOWN = "unknown"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

#: Domains follow the *proposed* (experimental) curriculum P00-P05; configurable.
DEFAULT_DOMAINS = frozenset(
    {
        "english_foundations",
        "mathematics_logic",
        "programming",
        "computer_systems",
        "natural_sciences",
        "interdisciplinary",
        "legal",  # owner decision ADR-0006 D1 (2026-12-01): statutes, bills, regulations
        "narrative_essays",  # owner decision ADR-0007 (2026-12-03): public-domain narrative prose and essays
    }
)


class ApprovalStatus(StrEnum):
    ACQUIRED = "acquired"
    QUARANTINED = "quarantined"
    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    REJECTED = "rejected"


class QualityStatus(StrEnum):
    NOT_REVIEWED = "not_reviewed"
    NEEDS_HUMAN_REVIEW = "needs_human_review"
    PASSED = "passed"
    FAILED = "failed"


class SyntheticStatus(StrEnum):
    UNKNOWN = "unknown"
    NOT_SYNTHETIC = "not_synthetic"  # asserted by a human reviewer with evidence
    SYNTHETIC = "synthetic"


class Split(StrEnum):
    UNASSIGNED = "unassigned"
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class DocumentRecord(BaseModel):
    """One document's provenance. Frozen, no extra fields, strict types."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = SCHEMA_VERSION
    document_id: str
    source_id: str
    canonical_url: str
    publication_date: str = UNKNOWN  # ISO-8601 date or "unknown"
    retrieval_date: str  # ISO-8601 UTC timestamp
    author: str = UNKNOWN
    revision: str = UNKNOWN
    license_id: str = UNKNOWN  # SPDX id when one exists, else an internal rights-status id (e.g. US-GOV-17-USC-105)
    rights_evidence: list[str] = Field(default_factory=list)
    authorship_evidence: list[str] = Field(default_factory=list)
    review_evidence: list[str] = Field(default_factory=list)
    reviewer: str = UNKNOWN
    raw_sha256: str
    extracted_sha256: str | None = None
    curated_sha256: str | None = None
    extraction_version: str | None = None
    language: str = UNKNOWN
    domain: str = UNKNOWN
    quality_status: QualityStatus = QualityStatus.NOT_REVIEWED
    approval_status: ApprovalStatus = ApprovalStatus.ACQUIRED
    family_id: str | None = None
    split: Split = Split.UNASSIGNED
    synthetic_status: SyntheticStatus = SyntheticStatus.UNKNOWN

    @field_validator("raw_sha256", "extracted_sha256", "curated_sha256")
    @classmethod
    def _hex_digest(cls, v: str | None) -> str | None:
        if v is not None and not SHA256_RE.match(v):
            raise ValueError("must be a lowercase hex SHA-256 digest")
        return v


def admission_violations(
    rec: DocumentRecord,
    *,
    allowed_licenses: frozenset[str],
    allowed_domains: frozenset[str] = DEFAULT_DOMAINS,
    allowed_languages: frozenset[str] = frozenset({"en"}),
) -> list[str]:
    """Return every reason ``rec`` may not enter the corpus (empty = admissible).

    Fail-closed: every condition must be positively established.
    """
    v: list[str] = []
    if rec.approval_status is not ApprovalStatus.APPROVED:
        v.append(f"approval_status={rec.approval_status.value}")
    if rec.quality_status is not QualityStatus.PASSED:
        v.append(f"quality_status={rec.quality_status.value}")
    if rec.synthetic_status is not SyntheticStatus.NOT_SYNTHETIC:
        v.append(f"synthetic_status={rec.synthetic_status.value}")
    if rec.license_id == UNKNOWN or rec.license_id not in allowed_licenses:
        v.append(f"license_not_allowed={rec.license_id}")
    for name in ("rights_evidence", "authorship_evidence", "review_evidence"):
        if not [e for e in getattr(rec, name) if e.strip()]:
            v.append(f"missing_{name}")
    if rec.reviewer in (UNKNOWN, "") or not rec.reviewer.strip():
        v.append("missing_reviewer")
    if rec.author == UNKNOWN:
        v.append("unknown_author")
    if rec.revision == UNKNOWN:
        v.append("unknown_revision")
    if rec.curated_sha256 is None:
        v.append("missing_curated_sha256")
    if rec.extracted_sha256 is None or rec.extraction_version is None:
        v.append("missing_extraction_trace")
    if rec.language not in allowed_languages:
        v.append(f"language_not_allowed={rec.language}")
    if rec.domain not in allowed_domains:
        v.append(f"domain_not_allowed={rec.domain}")
    if rec.family_id is None:
        v.append("missing_family_id")
    if rec.split is Split.UNASSIGNED:
        v.append("split_unassigned")
    return v


def migrate_record(raw: dict[str, Any]) -> DocumentRecord:
    """Migrate a legacy v1 manifest entry (scripts/validate_corpus.py format).

    v1 lacked authorship/rights/review evidence and extraction traces, so a
    migrated record can never be admissible without fresh human review: it is
    demoted to ``pending_review`` regardless of its v1 ``approved`` flag.
    """
    if raw.get("schema_version") == SCHEMA_VERSION:
        return DocumentRecord.model_validate(raw)
    if "schema_version" in raw:
        raise ValueError(f"unsupported schema_version={raw['schema_version']!r}")
    try:
        sha = raw["sha256"]
        return DocumentRecord(
            document_id=sha,
            source_id=UNKNOWN,
            canonical_url=raw["source_url"],
            retrieval_date=UNKNOWN,
            revision=raw.get("revision") or UNKNOWN,
            license_id=raw.get("license") or UNKNOWN,
            reviewer=raw.get("reviewer") or UNKNOWN,
            raw_sha256=sha,
            domain=raw.get("domain") or UNKNOWN,
            split=Split(raw["split"]) if raw.get("split") in {s.value for s in Split} else Split.UNASSIGNED,
            approval_status=ApprovalStatus.PENDING_REVIEW,
        )
    except KeyError as exc:  # missing provenance must not be papered over
        raise ValueError(f"legacy record lacks required field {exc}") from exc
