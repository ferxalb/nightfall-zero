"""scripts/fi_corpus_reconcile.py: synthetic exclusion, rule precheck, split preservation, unsigned drafts refused, predicted id.

Test-only fixtures (tiny strings, tmp dirs); nothing here enters a corpus.
"""

from __future__ import annotations

import hashlib
import json

import pytest
import scripts.fi_corpus_reconcile as fr
from pydantic import ValidationError

from rina.data.provenance.hetero_rule import SUPPORTED_LICENSES, HeteroFamilyRule
from rina.data.provenance.schema import DocumentRecord
from rina.data.snapshots import SnapshotConfig, freeze_snapshot

H = "a" * 64


def _rec(doc: str, text: str, split: str = "train", **kw) -> DocumentRecord:
    sha = hashlib.sha256(text.encode()).hexdigest()
    base = dict(
        document_id=doc, source_id="src", canonical_url="https://example.org/x", retrieval_date="2026-01-01T00:00:00Z",
        author="A. Author", revision="r1", license_id="CC0-1.0", rights_evidence=["r", "attribution:A. Author. X."],
        authorship_evidence=["a"], review_evidence=["test"], reviewer="tester", raw_sha256=H, extracted_sha256=sha,
        curated_sha256=sha, extraction_version="x/1", language="en", domain="programming", quality_status="passed",
        approval_status="approved", synthetic_status="not_synthetic", family_id=f"fam-{doc}", split=split,
    )  # fmt: skip
    return DocumentRecord.model_validate(base | kw)


def test_predicted_snapshot_id_matches_freeze(tmp_path):
    texts = {"src--a": "alpha text fixture " * 5, "src--b": "beta text fixture " * 5}
    recs = [_rec("src--a", texts["src--a"]), _rec("src--b", texts["src--b"], split="test")]
    cfg = SnapshotConfig(allowed_licenses=SUPPORTED_LICENSES)
    snap = freeze_snapshot(recs, texts, tmp_path, cfg)
    rows = [(r.document_id, r.curated_sha256, r.split.value, r.family_id) for r in recs]
    assert fr.predicted_snapshot_id(rows, cfg) == snap.name


def test_objective_and_generated_text_detected():
    objective = "Fix a borrowing error while preserving the caller's ownership."
    assert fr.generated_hits(
        "Some doc.\nFix a  borrowing error while preserving\nthe caller's ownership. End", [objective]
    ) == ["curriculum_objective_in_text"]
    assert fr.generated_hits("As an AI language model, I cannot.", []) == ["possible_generated_text"]
    assert fr.generated_hits("Ownership rules in Rust: each value has an owner.", [objective]) == []


def test_rule_precheck_mirrors_hetero_rule_conditions():
    spec = {"allowed": ["MIT"], "required": ["git_blob_sha1:"], "domain": "programming"}
    ok = _rec(
        "src--a",
        "t",
        license_id="MIT",
        approval_status="pending_review",
        rights_evidence=[
            f"license_text_sha256:{H}",
            "copyright_notice:Copyright (c) X",
            "git_blob_sha1:1",
            "attribution:X",
        ],
    )
    assert fr.rule_precheck(ok, spec, "x/1") is None
    no_notice = ok.model_copy(update={"rights_evidence": ["git_blob_sha1:1", "attribution:X"]})
    assert fr.rule_precheck(no_notice, spec, "x/1") == "license_text_or_copyright_notice_missing"
    assert fr.rule_precheck(ok, spec, "other/2") == "extraction_version_mismatch"
    assert (
        fr.rule_precheck(ok.model_copy(update={"license_id": "GPL-2.0"}), spec, "x/1") == "license_not_allowed_by_rule"
    )


def _cand(unit: str, chars: int = 100) -> dict:
    return {"source_id": "src", "unit_id": unit, "text_chars": chars}


def test_v1_heldout_assignment_preserved_and_conflicts_quarantined():
    v1 = {
        "src--v": {"split": "validation", "family_id": "src:v"},
        "src--t": {"split": "train", "family_id": "src:t"},
        "src--x": {"split": "test", "family_id": "src:x"},
    }
    new = {"src--n1": _cand("n1"), "src--n2": _cand("n2"), "src--n3": _cand("n3")}
    pairs = {("src--n1", "src--v"), ("src--n2", "src--t"), ("src--n2", "src--x")}
    res = fr.assign_splits(new, v1, pairs)
    assert res.split["src--n1"] == "validation" and res.family["src--n1"] == "src:v"
    assert res.conflicts == {"src--n2"}  # linked to v1 documents of two different splits
    assert [res.split[d] for d in ("src--v", "src--t", "src--x")] == ["validation", "train", "test"]
    assert res.split["src--n3"] in {"train", "validation", "test"}


def test_unsigned_drafts_are_refused():
    draft = {
        "rule_id": "fi-v2-src", "source_id": "src", "family": "f", "frame_sha256": [H], "seed": 1, "extraction_version": "x/1",
        "sample_document_ids": ["src--a"], "decision_log_sha256": "PENDING_OWNER", "evidence_manifest_sha256": H,
        "allowed_license_ids": ["CC0-1.0"], "domain": "programming", "language": "en", "min_sample": 1,
        "not_synthetic_basis": "PENDING_OWNER", "signer": "PENDING_OWNER", "signed_on": "PENDING_OWNER",
    }  # fmt: skip
    with pytest.raises(ValidationError):
        HeteroFamilyRule.model_validate(draft)
    blank = json.dumps(
        {"document_id": "src--a", "decision": "", "reviewer": "", "reason": "", "evidence": [], "decided_at": ""}
    )
    assert fr.decision_problems((blank + "\n").encode())
    signed = json.dumps(
        {
            "document_id": "src--a",
            "decision": "approve",
            "reviewer": "Test Reviewer",
            "reason": "ok",
            "evidence": ["e"],
            "decided_at": "2026-01-01T00:00:00+00:00",
        }
    )
    assert fr.decision_problems((signed + "\n").encode()) == []
    untagged = json.loads(signed) | {"decision": "reject", "reason": "bad"}
    assert fr.decision_problems((json.dumps(untagged) + "\n").encode())


def test_record_approval_refuses_placeholders_and_freeze_refuses_unsigned(tmp_path):
    p = fr.Paths(work=tmp_path / "w", snapshots=tmp_path / "s", out=tmp_path / "o")
    p.out.mkdir()
    (p.out / "inventory.jsonl").write_text("")
    with pytest.raises(SystemExit, match="no signed"):
        fr.freeze(p, dry_run=False)
    with pytest.raises(SystemExit, match="non-placeholder"):
        fr.record_approval(p, signer="PENDING_OWNER", statement="x", basis="y", checklist=False, rejects={})
    assert not p.snapshots.exists()


def test_candidate_language_normalised_and_tag_kept():
    prov = {"unit_id": "book", "raw": {"https://x": H}, "notes": {}}
    row = {k: "v" for k in ("source_id", "domain", "title", "canonical_url", "revision", "author", "license_id")}
    row |= {"attribution": "a", "publication_date": "1900", "rights_evidence": [], "authorship_evidence": []}
    row |= {"language": "en-GB", "extracted_sha256": H, "source_provenance_json": json.dumps(prov)}
    c = fr.candidate_of(row)
    assert (c["language"], c["language_tag"], fr.raw_digest(c)) == ("en", "en-GB", H)


def test_pinned_blob_must_match_committed_frame(tmp_path):
    frame = {"commit": "c0", "files": [{"path": "doc.md", "blob_sha1": "b1"}]}
    (tmp_path / "src.json").write_text(json.dumps(frame))
    c = {"source_id": "src", "unit_id": "doc.md", "revision": "o/r@c0:b1", "rights_evidence": ["git_blob_sha1:b1"]}
    assert fr.pinned_blob_problem(c, tmp_path) is None
    assert fr.pinned_blob_problem(c | {"rights_evidence": ["git_blob_sha1:zz"]}, tmp_path)
    assert fr.pinned_blob_problem(c | {"unit_id": "other.md"}, tmp_path)


def _staged(tmp_path):
    """Two sources: src (sample a,b; c flagged outside the sample; d plain), s2 (sample e)."""
    p = fr.Paths(work=tmp_path / "w", snapshots=tmp_path / "s", out=tmp_path / "o")
    (p.out / "admission").mkdir(parents=True)
    flags = {"src--c": ["short"]}
    docs = {"src--a": "src", "src--b": "src", "src--c": "src", "src--d": "src", "s2--e": "s2"}
    inv = [
        {"document_id": d, "status": "eligible", "record": {"source_id": s}, "extras": {"quality_flags": flags.get(d, []), "rejection_reasons": []}}
        for d, s in docs.items()
    ]  # fmt: skip
    (p.out / "inventory.jsonl").write_text("\n".join(json.dumps(x) for x in inv) + "\n")
    for sid, sample in (("src", ["src--a", "src--b"]), ("s2", ["s2--e"])):
        rule = {
            "rule_id": f"fi-v2-{sid}", "source_id": sid, "family": "f", "frame_sha256": [H], "seed": 1, "extraction_version": "x/1",
            "sample_document_ids": sample, "decision_log_sha256": "PENDING_OWNER", "evidence_manifest_sha256": H,
            "allowed_license_ids": ["CC0-1.0"], "domain": "programming", "language": "en", "min_sample": 1,
            "not_synthetic_basis": "PENDING_OWNER", "signer": "PENDING_OWNER", "signed_on": "PENDING_OWNER",
        }  # fmt: skip
        (p.out / "admission" / f"{sid}.rule.UNSIGNED.json").write_text(json.dumps(rule))
        (p.out / "admission" / f"{sid}.evidence-manifest.jsonl").write_text("{}\n")
    must = {"src--a", "src--b", "src--c", "s2--e"}
    documents = [
        {"document_id": d, "source_id": s, "split": "train", "must_decide_individually": d in must}
        for d, s in docs.items()
    ]
    draft = {"documents": documents, "documents_sha256": fr.digest_of(documents)}
    (p.out / "consolidated-approval.UNSIGNED.json").write_text(json.dumps(draft))
    return p


def test_flagged_outside_sample_deferrable_and_review_plan(tmp_path):
    p = _staged(tmp_path)
    assert fr.deferrable(p) == {"src": {"src--c"}, "s2": set()}
    plan = fr.review_plan(p)
    assert plan["src"]["to_review"] == 2 and plan["src"]["deferrable_flagged"] == 1
    assert plan["src"]["admitted_after_review"] == 3 and plan["s2"]["to_review"] == 1


def test_partial_approval_by_source_with_deferral(tmp_path):
    p = _staged(tmp_path)
    with pytest.raises(SystemExit, match="unknown"):
        fr.record_approval(p, signer="Owner Name", statement="I approve.", basis="human-authored docs", checklist=False, rejects={}, sources={"nope"})  # fmt: skip
    out = fr.record_approval(
        p, signer="Owner Name", statement="I approve.", basis="human-authored docs", checklist=False, rejects={},
        sources={"src"}, defer_flagged=True,
    )  # fmt: skip
    signed = json.loads((p.out / "consolidated-approval.json").read_text())
    assert out["approved"] == 3 and signed["sources"] == ["src"] and signed["deferred"] == ["src--c"]
    assert {d["document_id"] for d in signed["documents"]} == {"src--a", "src--b", "src--d"}
    log = (p.out / "review" / "src" / "decisions.jsonl").read_text().splitlines()
    assert sorted(json.loads(x)["document_id"] for x in log) == ["src--a", "src--b"]  # every sample doc decided
    assert not (p.out / "review" / "s2" / "decisions.jsonl").exists()  # the other source stays pending
