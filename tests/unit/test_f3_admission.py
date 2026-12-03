"""ADR-0007 heterogeneous family rule: per-document metadata preserved; unsigned, tampered, unsupported-license and failing-gate cases.

All texts, names and licenses are test-only and never enter a corpus.
"""

from __future__ import annotations

import hashlib
import json

import pytest
from pydantic import ValidationError

from rina.data.provenance import (
    DEFAULT_DOMAINS,
    ApprovalStatus,
    DocumentRecord,
    QualityStatus,
    Split,
    admission_violations,
)
from rina.data.provenance.hetero_rule import (
    SUPPORTED_LICENSES,
    HeteroFamilyRule,
    apply_hetero_rule,
    build_evidence_manifest,
)
from rina.data.quality.checks import ReviewDecision
from rina.data.scale.admission import PENDING, draft_rules

SRC = "pmc-oa-cloud"
LICS = ["CC-BY-4.0", "CC-BY-2.0", "CC0-1.0", "CC-BY-3.0"]
WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa".split()


def h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def text(i: int) -> str:
    return " ".join(f"{WORDS[(i * 7 + j * (i + 3)) % 16]}{(j * (i + 11)) % 97}" for j in range(300))


def make(n: int = 4):
    texts, recs, extras = {}, [], {}
    for i in range(n):
        t, did = text(i), f"{SRC}--PMC{i}"
        texts[did] = t
        recs.append(
            DocumentRecord(
                document_id=did,
                source_id=SRC,
                canonical_url=f"https://example.org/{i}",
                retrieval_date="2026-12-03T00:00:00+00:00",
                publication_date=str(2015 + i),
                author=f"Author {i}; Co-author {i}",
                revision=f"PMC{i}.1",
                license_id=LICS[i % 4],
                rights_evidence=[
                    f"pmc_json_license_code:{LICS[i % 4]}",
                    f"attribution:Author {i}. Title {i}. {LICS[i % 4]}",
                ],
                authorship_evidence=[f"journal:J{i}", "pre_genai_basis:publication year <= 2022"],
                raw_sha256=h(f"raw{i}"),
                extracted_sha256=h(t),
                extraction_version="x/1",
                language="en",
                domain="natural_sciences",
                quality_status=QualityStatus.NEEDS_HUMAN_REVIEW,
                approval_status=ApprovalStatus.PENDING_REVIEW,
                family_id=f"fam{i}",
                split=Split.TRAIN if i % 4 else Split.VALIDATION,
            )  # fmt: skip
        )
        extras[did] = {"rejection_reasons": [], "quality_flags": []}
    return recs, extras, texts


def dec(d: str, decision="approve", reason="checklist confirmed item by item") -> ReviewDecision:
    return ReviewDecision(document_id=d, decision=decision, reviewer="Test Reviewer", reason=reason, evidence=["checklist:all=true"], decided_at="2026-12-03T00:00:00+00:00")  # fmt: skip


def log(ds) -> bytes:
    return "".join(x.model_dump_json() + "\n" for x in ds).encode()


def rule_for(recs, extras, dlog, **kw) -> tuple[HeteroFamilyRule, bytes]:
    manifest = build_evidence_manifest(recs, extras)
    base = dict(
        rule_id="test-rule-v1", source_id=SRC, family="test family", frame_sha256=[h("frame")], seed=1, extraction_version="x/1",
        sample_document_ids=[r.document_id for r in recs[:2]], decision_log_sha256=hashlib.sha256(dlog).hexdigest(),
        evidence_manifest_sha256=hashlib.sha256(manifest).hexdigest(), allowed_license_ids=LICS, domain="natural_sciences", language="en",
        required_rights_markers=["pmc_json_license_code:"], min_sample=2, not_synthetic_basis="signer inspected the sample and sources",
        signer="Test Signer", signed_on="2026-12-03",
    )  # fmt: skip
    return HeteroFamilyRule.model_validate({**base, **kw}), manifest


def good():
    recs, extras, texts = make()
    dlog = log([dec(r.document_id) for r in recs[:2]])
    rule, manifest = rule_for(recs, extras, dlog)
    return recs, extras, texts, dlog, rule, manifest


def test_domain_added():
    assert "narrative_essays" in DEFAULT_DOMAINS


def test_per_document_metadata_preserved_and_admissible():
    recs, extras, texts, dlog, rule, manifest = good()
    approved, excluded = apply_hetero_rule(rule, recs, extras, texts, dlog, manifest)
    assert excluded == {} and len(approved) == 4
    by = {r.document_id: r for r in approved}
    for r in recs:  # nothing replaced by source-wide values
        a = by[r.document_id]
        assert (a.author, a.license_id, a.rights_evidence, a.authorship_evidence, a.split) == (
            r.author,
            r.license_id,
            r.rights_evidence,
            r.authorship_evidence,
            r.split,
        )
    assert len({a.author for a in approved}) == 4 and len({a.license_id for a in approved}) == 4
    for a in approved:
        assert admission_violations(a, allowed_licenses=SUPPORTED_LICENSES) == []
        assert a.reviewer == "Test Signer" and a.curated_sha256 == a.extracted_sha256


def test_unsigned_draft_is_rejected():
    recs, extras, _, dlog, rule, _ = good()
    d = json.loads(rule.model_dump_json()) | {
        "signer": PENDING,
        "signed_on": PENDING,
        "not_synthetic_basis": PENDING,
        "decision_log_sha256": PENDING,
    }
    with pytest.raises(ValidationError):
        HeteroFamilyRule.model_validate(d)
    for k in ("signer", "signed_on", "not_synthetic_basis"):
        with pytest.raises(ValidationError):
            HeteroFamilyRule.model_validate(json.loads(rule.model_dump_json()) | {k: PENDING})


def test_unsupported_license_in_rule_rejected():
    recs, extras, _, dlog, rule, _ = good()
    with pytest.raises(ValidationError):
        HeteroFamilyRule.model_validate(json.loads(rule.model_dump_json()) | {"allowed_license_ids": ["CC-BY-NC-4.0"]})
    with pytest.raises(ValidationError):
        HeteroFamilyRule.model_validate(json.loads(rule.model_dump_json()) | {"allowed_license_ids": ["unknown"]})


def test_document_license_outside_rule_excluded():
    recs, extras, texts = make()
    recs[1] = recs[1].model_copy(update={"license_id": "CC-BY-NC-4.0"})
    dlog = log([dec(r.document_id) for r in recs[:2]])
    rule, manifest = rule_for(
        recs, extras, dlog
    )  # manifest signed over the (bad) record: the license check must still fire
    approved, excluded = apply_hetero_rule(rule, recs, extras, texts, dlog, manifest)
    assert excluded == {"license_not_allowed_by_rule": 1}
    assert recs[1].document_id not in {a.document_id for a in approved}


def test_tampered_metadata_excluded():
    recs, extras, texts, dlog, rule, manifest = good()
    recs[2] = recs[2].model_copy(update={"author": "Someone Else"})  # changed after the signer inspected the manifest
    approved, excluded = apply_hetero_rule(rule, recs, extras, texts, dlog, manifest)
    assert excluded == {"metadata_differs_from_signed_manifest": 1} and len(approved) == 3
    recs, extras, texts, dlog, rule, manifest = good()
    extras[recs[3].document_id] = {
        "rejection_reasons": [],
        "quality_flags": ["x"],
    }  # candidate-stage evidence is bound too
    _, excluded = apply_hetero_rule(rule, recs, extras, texts, dlog, manifest)
    assert excluded == {"metadata_differs_from_signed_manifest": 1}


def test_tampered_log_or_manifest_refused():
    recs, extras, texts, dlog, rule, manifest = good()
    with pytest.raises(PermissionError, match="decision log"):
        apply_hetero_rule(rule, recs, extras, texts, dlog + b" ", manifest)
    with pytest.raises(PermissionError, match="evidence manifest"):
        apply_hetero_rule(rule, recs, extras, texts, dlog, manifest + b" ")


def test_gate_failures_refused():
    recs, extras, texts = make()
    for ds in (
        [dec(recs[0].document_id)],
        [dec(recs[0].document_id), dec(recs[1].document_id, "reject", "[rights] third-party figure")],
    ):
        dlog = log(ds)
        rule, manifest = rule_for(recs, extras, dlog)
        with pytest.raises(PermissionError, match="sample gate"):
            apply_hetero_rule(rule, recs, extras, texts, dlog, manifest)


def test_small_or_foreign_sample_refused():
    recs, extras, texts = make()
    dlog = log([dec(recs[0].document_id)])
    rule, manifest = rule_for(recs, extras, dlog, sample_document_ids=[recs[0].document_id])
    with pytest.raises(PermissionError, match="too small"):
        apply_hetero_rule(rule, recs, extras, texts, dlog, manifest)
    rule, manifest = rule_for(recs, extras, dlog, sample_document_ids=[f"{SRC}--NOPE"], min_sample=1)
    with pytest.raises(PermissionError, match="not a set of documents"):
        apply_hetero_rule(rule, recs, extras, texts, dlog, manifest)


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("author", "unknown", "missing_author"),
        ("rights_evidence", ["pmc_json_license_code:CC-BY-4.0"], "missing_attribution"),
        ("rights_evidence", ["other:x", "attribution:x"], "required_rights_marker_missing"),
        ("split", Split.UNASSIGNED, "split_unassigned"),
        ("language", "fr", "domain_or_language_mismatch"),
        ("authorship_evidence", [], "missing_rights_or_authorship_evidence"),
    ],
)
def test_per_document_requirements(field, value, reason):
    recs, extras, texts = make()
    recs[1] = recs[1].model_copy(update={field: value})
    dlog = log([dec(r.document_id) for r in recs[:2]])
    rule, manifest = rule_for(recs, extras, dlog)
    approved, excluded = apply_hetero_rule(rule, recs, extras, texts, dlog, manifest)
    assert excluded.get(reason) == 1 and recs[1].document_id not in {a.document_id for a in approved}


def test_family_split_straddle_refused():
    recs, extras, texts = make()
    recs[0] = recs[0].model_copy(update={"family_id": "same"})
    recs[1] = recs[1].model_copy(update={"family_id": "same", "split": Split.TRAIN})  # recs[0] is validation
    dlog = log([dec(r.document_id) for r in recs[:2]])
    rule, manifest = rule_for(recs, extras, dlog)
    with pytest.raises(PermissionError, match="span more than one split"):
        apply_hetero_rule(rule, recs, extras, texts, dlog, manifest)


def test_text_hash_and_quality_flags():
    recs, extras, texts = make()
    texts[recs[3].document_id] = texts[recs[3].document_id] + " altered"
    extras[recs[2].document_id] = {"rejection_reasons": [], "quality_flags": ["f"]}
    dlog = log([dec(r.document_id) for r in recs[:2]])
    rule, manifest = rule_for(recs, extras, dlog)
    _, excluded = apply_hetero_rule(rule, recs, extras, texts, dlog, manifest)
    assert excluded == {"extracted_text_missing_or_hash_mismatch": 1, "heuristic_quality_flags_not_human_reviewed": 1}


def test_draft_rules_write_only_unsigned(tmp_path):
    recs, extras, _ = make()
    ev = tmp_path / "ev"
    (ev / "review" / SRC).mkdir(parents=True)
    (ev / "acquisition-logs").mkdir()
    (ev / "records.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in recs))
    (ev / "candidates-processed.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "stage": "acquired",
                    "source_id": SRC,
                    "unit_id": r.document_id.split("--")[1],
                    "rejection_reasons": [],
                    "quality_flags": [],
                }
            )
            + "\n"
            for r in recs
        )
    )
    (ev / "review" / SRC / "sample.jsonl").write_text(
        "".join(json.dumps({"document_id": r.document_id, "decision": None}) + "\n" for r in recs[:2])
    )
    (ev / "acquisition-logs" / f"{SRC}.jsonl").write_text("{}\n")
    summary = draft_rules(ev, tmp_path / "adm")
    assert summary[SRC]["documents_in_manifest"] == 4
    draft = json.loads((tmp_path / "adm" / f"{SRC}.rule.UNSIGNED.json").read_text())
    assert draft["signer"] == PENDING
    with pytest.raises(ValidationError):
        HeteroFamilyRule.model_validate(draft)


def test_curation_removes_only_verified_wrappers_and_requires_approval():
    from rina.data.scale.curate import curate_records, curate_text, rule_coverage

    gov = (
        "[Congressional Bills 118th Congress]\n[From the U.S. Government Publishing Office]\n[H.R. 1 Introduced (IH)]\n\n<DOC>\n\n118th CONGRESS\n\n"
        + "_" * 70
        + "\n\n    IN THE HOUSE\n\nSEC. 1. text with <b> and a < b.\n"
        + "body words here. " * 40
        + "\n                                 <all>\n"
    )
    out, removed = curate_text(gov, "govinfo-bills-118-scale")
    assert (
        out.startswith("[H.R. 1 Introduced (IH)]\n") and "<all>" not in out and "<DOC>" not in out and "____" not in out
    )
    assert "SEC. 1. text with <b> and a < b." in out and removed["all_footer"] == 1
    code = "x = 1 < 2\n<module>\n"
    assert curate_text(code, "cpython-docs-v3-10-0") == (code, {})  # code and angle brackets untouched
    assert rule_coverage({"d": ("govinfo-bills-118-scale", gov)})["govinfo-bills-118-scale"]["gpo_banner"] == 1
    recs, extras, texts = make()
    with pytest.raises(PermissionError):
        curate_records(recs, texts)


def test_end_to_end_admit_curate_freeze_load(tmp_path):
    from rina.data.scale.curate import curate_records
    from rina.data.snapshots import SnapshotConfig, freeze_snapshot, load_snapshot, verify_snapshot

    recs, extras, texts, dlog, rule, manifest = good()
    approved, excluded = apply_hetero_rule(rule, recs, extras, texts, dlog, manifest)
    cur, ctexts, _ = curate_records(approved, texts)
    snap = freeze_snapshot(cur, ctexts, tmp_path, SnapshotConfig(allowed_licenses=SUPPORTED_LICENSES))
    assert verify_snapshot(snap) == []
    table = load_snapshot(snap).to_pylist()
    assert sorted(r["license_id"] for r in table) == sorted(LICS)  # per-document licenses survive the freeze
    assert {r["author"] for r in table} == {f"Author {i}; Co-author {i}" for i in range(4)}
