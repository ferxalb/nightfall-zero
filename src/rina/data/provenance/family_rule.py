"""ADR-0006 step 6-7: sample gate and application of a human-signed source-family admission rule.

Nothing here decides anything. ``sample_gate`` only *reads* human ``ReviewDecision``s. ``apply_rule`` turns
``pending_review`` records into ``approved`` ones only under a rule a human signed, after the gate passed and
the rule's hash binding to the exact decision log verified. Every exclusion is counted and returned. The output
still has to pass ``admission_violations`` inside ``freeze_snapshot``.

Rejection reasons must start with a class tag: ``[rights]``, ``[authorship]``, ``[quality]`` or ``[other]``.
An untagged rejection counts as a rights failure (fail-closed).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator

from rina.data.deduplication.dedup import assign_split, brute_force_pairs, shingles
from rina.data.provenance.schema import (
    SHA256_RE,
    UNKNOWN,
    ApprovalStatus,
    DocumentRecord,
    QualityStatus,
    SyntheticStatus,
)
from rina.data.quality.checks import ReviewDecision

REASON_TAG = re.compile(r"^\[(rights|authorship|quality|other)\]\s*\S")
GATE_CLASSES = frozenset({"rights", "authorship"})
NEAR_DUP_THRESHOLD = 0.8


def rejection_class(reason: str) -> str:
    m = REASON_TAG.match(reason.strip())
    return m[1] if m else "rights"  # untagged => worst case


def parse_decisions(log_bytes: bytes) -> list[ReviewDecision]:
    return [ReviewDecision.model_validate_json(x) for x in log_bytes.decode("utf-8").splitlines() if x.strip()]


def sample_gate(sample_ids: list[str], decisions: list[ReviewDecision]) -> dict:
    """ADR-0006 step 6. ``passed`` requires every sampled document decided and no rights/authorship rejection."""
    sample = set(sample_ids)
    by_doc: dict[str, list[ReviewDecision]] = {}
    for d in decisions:
        by_doc.setdefault(d.document_id, []).append(d)
    conflicting = sorted(k for k, v in by_doc.items() if len({x.decision for x in v}) > 1)
    decided = {k: v[-1] for k, v in by_doc.items() if k in sample}
    rejects = Counter(rejection_class(d.reason) for d in decided.values() if d.decision == "reject")
    gate_failures = sum(rejects[c] for c in GATE_CLASSES)
    return {
        "sample_size": len(sample),
        "decided": len(decided),
        "undecided": len(sample - set(decided)),
        "approved": sum(d.decision == "approve" for d in decided.values()),
        "rejected_by_class": dict(sorted(rejects.items())),
        "conflicting_decisions": conflicting,
        "decisions_outside_sample": len(set(by_doc) - sample),
        "passed": not (sample - set(decided)) and gate_failures == 0 and not conflicting,
        "family_quarantined": gate_failures > 0,
    }


def _filled(v: str) -> str:
    if not v.strip() or v.strip().lower() in {UNKNOWN, "pending", "pending_owner", "tbd"}:
        raise ValueError("must be filled in by the signer")
    return v


class FamilyRule(BaseModel):
    """A source-family admission rule. Only a human creates and signs one (ADR-0006 step 7)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{2,80}$")
    source_id: str
    family: str  # frame definition, verbatim from the sample manifest
    frame_sha256: tuple[str, ...] = Field(min_length=1)
    seed: int
    extraction_version: str
    sample_document_ids: tuple[str, ...] = Field(min_length=1)
    decision_log_sha256: str
    license_id: str
    domain: str
    language: str
    author: str
    rights_evidence: tuple[str, ...] = Field(min_length=1)
    authorship_evidence: tuple[str, ...] = Field(min_length=1)
    not_synthetic_basis: str  # the signer's stated basis for synthetic_status=not_synthetic
    signer: str
    signed_on: str

    @field_validator(
        "source_id", "family", "extraction_version", "license_id", "domain", "language", "author",
        "not_synthetic_basis", "signer", "signed_on",
    )  # fmt: skip
    @classmethod
    def _required(cls, v: str) -> str:
        return _filled(v)

    @field_validator("frame_sha256", "sample_document_ids")
    @classmethod
    def _hexes(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if not all(SHA256_RE.match(x) for x in v):
            raise ValueError("must be SHA-256 hex digests")
        return v

    @field_validator("decision_log_sha256")
    @classmethod
    def _hex(cls, v: str) -> str:
        if not SHA256_RE.match(v):
            raise ValueError("must be a SHA-256 hex digest")
        return v

    @field_validator("rights_evidence", "authorship_evidence")
    @classmethod
    def _nonblank(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if not all(x.strip() for x in v):
            raise ValueError("evidence entries must be non-blank")
        return v


def apply_rule(
    rule: FamilyRule,
    records: list[DocumentRecord],
    checks: Mapping[str, dict],
    quality_flags: Mapping[str, list[str]],
    texts: Mapping[str, str],
    decision_log: bytes,
) -> tuple[list[DocumentRecord], dict[str, int]]:
    """Return (approved records, exclusion counts). Raises if the rule is not bound to a passing gate."""
    if hashlib.sha256(decision_log).hexdigest() != rule.decision_log_sha256:
        raise PermissionError("decision log does not match the hash the signer signed")
    decisions = parse_decisions(decision_log)
    gate = sample_gate(list(rule.sample_document_ids), decisions)
    if not gate["passed"]:
        raise PermissionError(f"sample gate not passed: {json.dumps(gate, sort_keys=True)}")
    decided = {d.document_id: d for d in decisions}
    excluded: Counter[str] = Counter()
    eligible: list[DocumentRecord] = []
    for r in records:
        chk, text, dec = checks.get(r.document_id), texts.get(r.document_id), decided.get(r.document_id)
        why = None
        if r.source_id != rule.source_id:
            why = "other_source"
        elif r.approval_status is not ApprovalStatus.PENDING_REVIEW:
            why = f"status_{r.approval_status.value}"
        elif dec is not None and dec.decision == "reject":
            why = "rejected_by_reviewer"
        elif r.quality_status is QualityStatus.FAILED:
            why = "objective_quality_failure"
        elif chk is None or chk.get("problems"):
            why = "provenance_check_missing_or_failed"
        elif r.extraction_version != rule.extraction_version:
            why = "extraction_version_mismatch"
        elif r.revision == UNKNOWN or r.family_id is None:
            why = "missing_revision_or_family"
        elif text is None or hashlib.sha256(text.encode("utf-8")).hexdigest() != r.extracted_sha256:
            why = "extracted_text_missing_or_hash_mismatch"
        elif quality_flags.get(r.document_id) and dec is None:
            why = "heuristic_quality_flags_not_human_reviewed"
        if why:
            excluded[why] += 1
        else:
            eligible.append(r)
    sh = {r.document_id: shingles(texts[r.document_id]) for r in eligible}
    near = {d for pair in brute_force_pairs(sh, NEAR_DUP_THRESHOLD) for d in pair}  # both members excluded
    excluded["near_duplicate"] += len(near)
    approved = []
    for r in eligible:
        if r.document_id in near:
            continue
        chk, dec = checks[r.document_id], decided.get(r.document_id)
        review = [f"rule:{rule.rule_id}", f"decision_log_sha256:{rule.decision_log_sha256}"]
        if dec is not None:
            review.append(f"sample_decision:approve:{dec.reviewer}:{dec.decided_at}")
        authorship = [*rule.authorship_evidence, f"govinfo_package:{r.revision}"]
        if chk.get("sponsor_line_candidate"):
            authorship.append(f"sponsor_line:{chk['sponsor_line_candidate']}")
        approved.append(
            DocumentRecord.model_validate(
                {
                    **r.model_dump(),
                    "author": rule.author,
                    "license_id": rule.license_id,
                    "rights_evidence": [*rule.rights_evidence, f"url:{r.canonical_url}", f"raw_sha256:{r.raw_sha256}"],
                    "authorship_evidence": authorship,
                    "review_evidence": review,
                    "reviewer": rule.signer,
                    "language": rule.language,
                    "domain": rule.domain,
                    "quality_status": QualityStatus.PASSED,
                    "approval_status": ApprovalStatus.APPROVED,
                    "synthetic_status": SyntheticStatus.NOT_SYNTHETIC,
                    "curated_sha256": r.extracted_sha256,  # curated text == extracted text (no edits)
                    "split": assign_split(r.family_id),
                }
            )
        )
    return approved, dict(sorted((k, v) for k, v in excluded.items() if v))
