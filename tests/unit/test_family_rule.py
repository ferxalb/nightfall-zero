"""ADR-0006 gate and rule application. All texts and names are test-only and never enter a corpus."""

from __future__ import annotations

import hashlib

import pytest
from pydantic import ValidationError

from rina.data.provenance import ApprovalStatus, DocumentRecord, QualityStatus, admission_violations
from rina.data.provenance.family_rule import FamilyRule, apply_rule, rejection_class, sample_gate
from rina.data.quality.checks import ReviewDecision
from rina.data.snapshots import SnapshotConfig, freeze_snapshot, load_snapshot

LIC = "US-GOV-17-USC-105"
WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa".split()


def h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def text(i: int) -> str:  # distinct, non-near-duplicate test texts
    return " ".join(f"{WORDS[(i * 7 + j * (i + 3)) % 16]}{(j * (i + 11)) % 97}" for j in range(300))


def make(n: int):
    texts, recs, checks = {}, [], {}
    for i in range(n):
        t = text(i)
        d = h(f"raw{i}")
        texts[d] = t
        recs.append(
            DocumentRecord(
                document_id=d,
                source_id="govinfo-bills",
                canonical_url=f"https://www.govinfo.gov/x/{i}",
                retrieval_date="2026-12-02T00:00:00+00:00",
                raw_sha256=d,
                extracted_sha256=h(t),
                extraction_version="rina-extract/0.1.0:html",
                quality_status=QualityStatus.NEEDS_HUMAN_REVIEW,
                approval_status=ApprovalStatus.PENDING_REVIEW,
                revision=f"BILLS-118hr{i}ih",
                family_id=f"BILLS-118hr{i}",
            )  # fmt: skip
        )
        checks[d] = {"document_id": d, "problems": [], "sponsor_line_candidate": "Mr. Test"}
    return recs, checks, texts


def dec(d: str, decision="approve", reason="checklist confirmed") -> ReviewDecision:
    return ReviewDecision(document_id=d, decision=decision, reviewer="Test Reviewer", reason=reason,
                          evidence=["checklist:all=true"], decided_at="2026-12-02T00:00:00+00:00")  # fmt: skip


def log(decisions) -> bytes:
    return "".join(x.model_dump_json() + "\n" for x in decisions).encode()


def rule(sample, logbytes, **over) -> FamilyRule:
    base = dict(
        rule_id="govinfo-bills-118-introduced.v1", source_id="govinfo-bills", family="test frame",
        frame_sha256=[h("frame")], seed=1, extraction_version="rina-extract/0.1.0:html",
        sample_document_ids=sample, decision_log_sha256=hashlib.sha256(logbytes).hexdigest(), license_id=LIC,
        domain="legal", language="en", author="United States Congress", rights_evidence=["17 USC 105"],
        authorship_evidence=["collection header"], not_synthetic_basis="test basis", signer="Test Signer",
        signed_on="2026-12-02",
    )  # fmt: skip
    return FamilyRule.model_validate({**base, **over})


def test_rejection_class_tags_and_fail_closed_default():
    assert rejection_class("[quality] garbled table") == "quality"
    assert rejection_class("looks off") == "rights"  # untagged => worst case


def test_gate_requires_all_decided_and_trips_on_rights_or_authorship():
    ids = [h(str(i)) for i in range(3)]
    assert not sample_gate(ids, [dec(ids[0]), dec(ids[1])])["passed"]  # one undecided
    assert sample_gate(ids, [dec(x) for x in ids])["passed"]
    q = sample_gate(ids, [dec(ids[0]), dec(ids[1]), dec(ids[2], "reject", "[quality] truncated")])
    assert q["passed"] and not q["family_quarantined"]  # quality-only rejection does not trip the gate
    for cls in ("rights", "authorship"):
        g = sample_gate(ids, [dec(ids[0]), dec(ids[1]), dec(ids[2], "reject", f"[{cls}] reason")])
        assert not g["passed"] and g["family_quarantined"]
    conflict = sample_gate(ids, [dec(x) for x in ids] + [dec(ids[0], "reject", "[quality] x")])
    assert not conflict["passed"] and conflict["conflicting_decisions"] == [ids[0]]


@pytest.mark.parametrize("field", ["signer", "signed_on", "not_synthetic_basis", "author"])
def test_unsigned_or_blank_rule_refused(field):
    with pytest.raises(ValidationError):
        rule([h("a")], b"", **{field: ""})
    with pytest.raises(ValidationError):
        rule([h("a")], b"", **{field: "PENDING"})


def test_rule_bound_to_exact_decision_log():
    recs, checks, texts = make(3)
    lb = log([dec(recs[0].document_id)])
    r = rule([recs[0].document_id], lb)
    with pytest.raises(PermissionError, match="does not match"):
        apply_rule(r, recs, checks, {}, texts, lb + b"\n")


def test_rule_refused_when_gate_fails():
    recs, checks, texts = make(2)
    lb = log([dec(recs[0].document_id, "reject", "[rights] third-party insert")])
    with pytest.raises(PermissionError, match="gate"):
        apply_rule(rule([recs[0].document_id], lb), recs, checks, {}, texts, lb)


def test_apply_excludes_fail_closed_and_output_is_admissible_and_freezable(tmp_path):
    recs, checks, texts = make(8)
    ids = [r.document_id for r in recs]
    recs[1] = DocumentRecord.model_validate({**recs[1].model_dump(), "quality_status": "failed"})
    recs[2] = DocumentRecord.model_validate({**recs[2].model_dump(), "approval_status": "quarantined"})
    checks[ids[3]] = {**checks[ids[3]], "problems": ["third_party_rights_marker(copyright)"]}
    texts[ids[4]] = texts[ids[4]] + " tampered"
    flags = {ids[5]: ["repeated_lines(0.40)"]}  # heuristic flag on an unsampled doc
    lb = log([dec(ids[0]), dec(ids[6], "reject", "[quality] garbled")])
    approved, excluded = apply_rule(rule([ids[0], ids[6]], lb), recs, checks, flags, texts, lb)
    assert {a.document_id for a in approved} == {ids[0], ids[7]}
    assert excluded == {
        "extracted_text_missing_or_hash_mismatch": 1, "heuristic_quality_flags_not_human_reviewed": 1,
        "objective_quality_failure": 1, "provenance_check_missing_or_failed": 1, "rejected_by_reviewer": 1,
        "status_quarantined": 1,
    }  # fmt: skip
    for a in approved:
        assert admission_violations(a, allowed_licenses=frozenset({LIC})) == []
        assert a.reviewer == "Test Signer" and a.review_evidence[0] == "rule:govinfo-bills-118-introduced.v1"
    evidence = approved[0].review_evidence + approved[1].review_evidence
    assert any(e.startswith("sample_decision:approve") for e in evidence)
    snap = freeze_snapshot(approved, {a.document_id: texts[a.document_id] for a in approved}, tmp_path,
                           SnapshotConfig(allowed_licenses=frozenset({LIC})))  # fmt: skip
    assert load_snapshot(snap).num_rows == 2


def test_near_duplicates_excluded_both_ways():
    recs, checks, texts = make(3)
    ids = [r.document_id for r in recs]
    texts[ids[2]] = texts[ids[1]] + " extra"
    recs[2] = DocumentRecord.model_validate({**recs[2].model_dump(), "extracted_sha256": h(texts[ids[2]])})
    lb = log([dec(ids[0])])
    approved, excluded = apply_rule(rule([ids[0]], lb), recs, checks, {}, texts, lb)
    assert [a.document_id for a in approved] == [ids[0]] and excluded == {"near_duplicate": 2}
