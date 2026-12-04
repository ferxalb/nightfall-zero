"""ADR-0007 decision 3: heterogeneous source-family admission rule (per-document author, license, attribution, evidence).

``apply_rule`` (ADR-0006) stamps one author/license on a whole family; that is wrong for PMC articles or public-domain books where
every document has its own authors and license version. A ``HeteroFamilyRule`` instead:

* binds, by SHA-256, to the exact human decision log, to the exact per-document evidence manifest the signer inspected
  (``evidence_manifest``) and to the exact review sample;
* admits a document only if its OWN recorded license is in the signed ``allowed_license_ids`` (which must be a subset of
  ``SUPPORTED_LICENSES``), it has an author, an attribution string, rights and authorship evidence and every signed
  ``required_rights_markers`` entry;
* keeps every per-document field (author, license, evidence, attribution, publication date, revision, split); it never
  replaces them with source-wide metadata and never invents a synthetic-status assertion beyond the signer's stated basis.

Nothing here decides anything: it only applies a rule a human signed. An unsigned draft fails validation.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator

from rina.data.deduplication.dedup import brute_force_pairs, shingles
from rina.data.provenance.family_rule import NEAR_DUP_THRESHOLD, parse_decisions, sample_gate
from rina.data.provenance.schema import (
    SHA256_RE,
    UNKNOWN,
    ApprovalStatus,
    DocumentRecord,
    QualityStatus,
    Split,
    SyntheticStatus,
)

#: Internal rights identifier (not an SPDX id): the pinned PEP's own Copyright section dedicates it to the public domain and does not name CC0.
PEP_PD_DEDICATION = "NZ-PEP-PUBLIC-DOMAIN-DEDICATION"
#: Licenses whose terms require the copyright notice and license text to travel with the work: a record must carry both as evidence.
NOTICE_REQUIRED = frozenset({"MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "PostgreSQL"})
LICENSE_TEXT_PREFIX = "license_text_sha256:"
COPYRIGHT_NOTICE_PREFIX = "copyright_notice:"

#: License identifiers the owner approved for implementation (ADR-0007 owner decisions, 2026-12-03). A rule may only narrow this.
#: CC BY / CC0 (verified per article), PSF-2.0 and 0BSD (documentation/code), plus the two internal rights-status ids.
SUPPORTED_LICENSES = frozenset(
    {
        "CC-BY-2.0",
        "CC-BY-2.5",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "CC0-1.0",
        "PSF-2.0",
        "0BSD",
        # F3-B1 owner authorization (2026-12-04): implementation and candidate registration only, not admission.
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "Apache-2.0",
        "PostgreSQL",
        PEP_PD_DEDICATION,  # explicit "placed in the public domain" statement of a pinned PEP; NEVER CC0 unless the PEP itself says CC0
        "US-GOV-17-USC-105",
        "US-PD-pre-1931-publication",  # US term only; non-US status is NOT established (ADR-0007)
    }
)
ATTRIBUTION_PREFIX = "attribution:"
PLACEHOLDERS = {UNKNOWN, "pending", "pending_owner", "tbd", ""}


def _filled(v: str) -> str:
    if v.strip().lower() in PLACEHOLDERS:
        raise ValueError("must be filled in by the signer")
    return v


def record_digest(rec: DocumentRecord, extras: Mapping[str, object] | None = None) -> str:
    """SHA-256 over the per-document evidence a signer inspects (everything except approval state).

    ``extras`` carries the candidate-stage fields that are not part of ``DocumentRecord`` (automatic problems, quality flags).
    """
    d = rec.model_dump(mode="json")
    keep = (
        "document_id", "source_id", "canonical_url", "publication_date", "author", "revision", "license_id",
        "rights_evidence", "authorship_evidence", "raw_sha256", "extracted_sha256", "extraction_version",
        "language", "domain", "family_id", "split",
    )  # fmt: skip
    body = {k: d[k] for k in keep} | {"extras": dict(extras or {})}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def build_evidence_manifest(records: list[DocumentRecord], extras: Mapping[str, Mapping[str, object]]) -> bytes:
    """Deterministic JSONL manifest ``{"document_id", "digest"}`` the signer binds the rule to (hash it, sign the hash)."""
    lines = [
        json.dumps(
            {"document_id": r.document_id, "digest": record_digest(r, extras.get(r.document_id))}, sort_keys=True
        )
        for r in sorted(records, key=lambda r: r.document_id)
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


class HeteroFamilyRule(BaseModel):
    """Signed by a human. Every ``signer`` field is required; unsigned drafts are rejected at construction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{2,80}$")
    source_id: str
    family: str
    frame_sha256: tuple[str, ...] = Field(min_length=1)
    seed: int
    extraction_version: str
    sample_document_ids: tuple[str, ...] = Field(min_length=1)
    decision_log_sha256: str
    evidence_manifest_sha256: str
    allowed_license_ids: tuple[str, ...] = Field(min_length=1)
    domain: str
    language: str
    required_rights_markers: tuple[str, ...] = ()
    forbidden_evidence_markers: tuple[str, ...] = ()
    min_sample: int = Field(ge=1)
    not_synthetic_basis: str
    signer: str
    signed_on: str

    @field_validator(
        "source_id", "family", "extraction_version", "domain", "language", "not_synthetic_basis", "signer", "signed_on"
    )
    @classmethod
    def _required(cls, v: str) -> str:
        return _filled(v)

    @field_validator("frame_sha256")
    @classmethod
    def _hexes(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if not all(SHA256_RE.match(x) for x in v):
            raise ValueError("must be SHA-256 hex digests")
        return v

    @field_validator("sample_document_ids")
    @classmethod
    def _ids(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if not all(x.strip() and "--" in x for x in v):
            raise ValueError("sample ids must be document ids of the form <source>--<unit>")
        return v

    @field_validator("decision_log_sha256", "evidence_manifest_sha256")
    @classmethod
    def _hex(cls, v: str) -> str:
        if not SHA256_RE.match(v):
            raise ValueError("must be a SHA-256 hex digest")
        return v

    @field_validator("allowed_license_ids")
    @classmethod
    def _licenses(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        bad = sorted(set(v) - SUPPORTED_LICENSES)
        if bad:
            raise ValueError(f"unsupported license ids: {bad}")
        return v


def _digest_matches(manifest: bytes) -> dict[str, str]:
    return {
        j["document_id"]: j["digest"]
        for j in (json.loads(x) for x in manifest.decode("utf-8").splitlines() if x.strip())
    }


def apply_hetero_rule(
    rule: HeteroFamilyRule,
    records: list[DocumentRecord],
    extras: Mapping[str, Mapping[str, object]],
    texts: Mapping[str, str],
    decision_log: bytes,
    manifest: bytes,
) -> tuple[list[DocumentRecord], dict[str, int]]:
    """Return (approved records, exclusion counts). Raises when the rule is not bound to a passing gate and the exact evidence.

    ``extras[document_id]`` must contain ``rejection_reasons`` and ``quality_flags`` lists (candidate-stage evidence).
    """
    if hashlib.sha256(decision_log).hexdigest() != rule.decision_log_sha256:
        raise PermissionError("decision log does not match the hash the signer signed")
    if hashlib.sha256(manifest).hexdigest() != rule.evidence_manifest_sha256:
        raise PermissionError("evidence manifest does not match the hash the signer signed")
    signed = _digest_matches(manifest)
    source_ids = sorted(d for d in signed if d.startswith(rule.source_id + "--"))
    sample = list(rule.sample_document_ids)
    if len(set(sample)) != len(sample) or not set(sample) <= set(source_ids):
        raise PermissionError("review sample is not a set of documents from the signed manifest")
    if len(sample) < min(rule.min_sample, len(source_ids)):
        raise PermissionError(
            f"review sample too small: {len(sample)} < min(min_sample={rule.min_sample}, n={len(source_ids)})"
        )
    decisions = parse_decisions(decision_log)
    gate = sample_gate(sample, decisions)
    if not gate["passed"]:
        raise PermissionError(f"sample gate not passed: {json.dumps(gate, sort_keys=True)}")
    decided = {d.document_id: d for d in decisions}
    allowed = set(rule.allowed_license_ids)
    excluded: Counter[str] = Counter()
    eligible: list[DocumentRecord] = []
    for r in records:
        ex, text, dec = extras.get(r.document_id), texts.get(r.document_id), decided.get(r.document_id)
        ev = " | ".join(r.rights_evidence + r.authorship_evidence)
        why = None
        if r.source_id != rule.source_id:
            why = "other_source"
        elif r.document_id not in signed:
            why = "not_in_signed_manifest"
        elif record_digest(r, ex) != signed[r.document_id]:
            why = "metadata_differs_from_signed_manifest"
        elif r.approval_status is not ApprovalStatus.PENDING_REVIEW:
            why = f"status_{r.approval_status.value}"
        elif dec is not None and dec.decision == "reject":
            why = "rejected_by_reviewer"
        elif r.quality_status is QualityStatus.FAILED:
            why = "objective_quality_failure"
        elif ex is None or ex.get("rejection_reasons"):
            why = "automatic_problem_or_missing_candidate_evidence"
        elif r.license_id not in allowed or r.license_id not in SUPPORTED_LICENSES:
            why = "license_not_allowed_by_rule"
        elif r.author.strip().lower() in PLACEHOLDERS:
            why = "missing_author"
        elif r.license_id in NOTICE_REQUIRED and not (
            any(
                e.startswith(LICENSE_TEXT_PREFIX) and SHA256_RE.match(e[len(LICENSE_TEXT_PREFIX) :])
                for e in r.rights_evidence
            )
            and any(
                e.startswith(COPYRIGHT_NOTICE_PREFIX) and e[len(COPYRIGHT_NOTICE_PREFIX) :].strip()
                for e in r.rights_evidence
            )
        ):
            why = "license_text_or_copyright_notice_missing"
        elif not any(
            e.startswith(ATTRIBUTION_PREFIX) and e[len(ATTRIBUTION_PREFIX) :].strip() for e in r.rights_evidence
        ):
            why = "missing_attribution"
        elif not r.authorship_evidence or not [e for e in r.rights_evidence if not e.startswith(ATTRIBUTION_PREFIX)]:
            why = "missing_rights_or_authorship_evidence"
        elif any(m not in ev for m in rule.required_rights_markers):
            why = "required_rights_marker_missing"
        elif any(m in ev for m in rule.forbidden_evidence_markers):
            why = "forbidden_evidence_marker_present"
        elif r.domain != rule.domain or r.language != rule.language:
            why = "domain_or_language_mismatch"
        elif r.extraction_version != rule.extraction_version:
            why = "extraction_version_mismatch"
        elif r.revision == UNKNOWN or r.family_id is None:
            why = "missing_revision_or_family"
        elif r.split is Split.UNASSIGNED:
            why = "split_unassigned"
        elif text is None or hashlib.sha256(text.encode("utf-8")).hexdigest() != r.extracted_sha256:
            why = "extracted_text_missing_or_hash_mismatch"
        elif ex.get("quality_flags") and dec is None:
            why = "heuristic_quality_flags_not_human_reviewed"
        if why:
            excluded[why] += 1
        else:
            eligible.append(r)
    sh = {r.document_id: shingles(texts[r.document_id]) for r in eligible}
    near = {d for pair in brute_force_pairs(sh, NEAR_DUP_THRESHOLD) for d in pair}
    excluded["near_duplicate"] += len(near)
    approved: list[DocumentRecord] = []
    for r in eligible:
        if r.document_id in near:
            continue
        dec = decided.get(r.document_id)
        review = [
            f"rule:{rule.rule_id}",
            f"decision_log_sha256:{rule.decision_log_sha256}",
            f"evidence_manifest_sha256:{rule.evidence_manifest_sha256}",
        ]
        if dec is not None:
            review.append(f"sample_decision:approve:{dec.reviewer}:{dec.decided_at}")
        approved.append(
            DocumentRecord.model_validate(
                {
                    **r.model_dump(),  # author, license_id, rights/authorship evidence, publication date, split: all per-document
                    "review_evidence": review,
                    "reviewer": rule.signer,
                    "quality_status": QualityStatus.PASSED,
                    "approval_status": ApprovalStatus.APPROVED,
                    "synthetic_status": SyntheticStatus.NOT_SYNTHETIC,
                    "curated_sha256": r.extracted_sha256,  # curated text == extracted text (no edits)
                }
            )
        )
    by_family: dict[str, set[str]] = defaultdict(set)
    for r in approved:
        by_family[r.family_id or ""].add(r.split.value)
    straddling = sorted(f for f, s in by_family.items() if len(s) > 1)
    if straddling:
        raise PermissionError(f"families span more than one split: {straddling[:5]}")
    return approved, dict(sorted((k, v) for k, v in excluded.items() if v))
