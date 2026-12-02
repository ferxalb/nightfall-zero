"""scripts/f2_review.py record/status: imports only what a human entered, all-or-nothing. Test-only data."""

from __future__ import annotations

import argparse
import hashlib
import json

import pytest
import scripts.f2_review as rv

from rina.data.quality.checks import QualityReport, ReviewQueue


@pytest.fixture
def work(tmp_path, monkeypatch):
    w, e = tmp_path / "w", tmp_path / "e"
    e.mkdir()
    ids = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(3)]
    w.mkdir()
    (w / "review-sample.jsonl").write_text(
        "".join(
            json.dumps({"document_id": d, "package_id": f"BILLS-118hr{i}ih", "url": f"u{i}"}) + "\n"
            for i, d in enumerate(ids)
        )  # fmt: skip
    )
    q = ReviewQueue(w / "review")
    for d in ids:
        q.enqueue(d, QualityReport())
    monkeypatch.setattr(rv, "WORK", w)
    monkeypatch.setattr(rv, "EVIDENCE", e)
    return w, ids


def export(tmp_path, ids, entries, reviewer="Test Reviewer", packet=None):
    sample = [{"document_id": d} for d in ids]
    data = {"packet": packet or rv._packet_id(sample), "reviewer": reviewer,
            "decisions": [{"document_id": d, **x} for d, x in zip(ids, entries, strict=True)]}  # fmt: skip
    p = tmp_path / "export.json"
    p.write_text(json.dumps(data))
    return argparse.Namespace(file=str(p), reviewer=reviewer)


ALL = {k: True for k in rv.CHECKLIST}
UNDECIDED = {"checklist": {}, "decision": None}


def decisions(w):
    p = w / "review" / "decisions.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def test_records_only_human_entries_and_skips_undecided(work, tmp_path):
    w, ids = work
    a = export(tmp_path, ids, [{"checklist": ALL, "decision": "approve", "decided_at": "t1"},
                               {"checklist": {}, "decision": "reject", "reject_class": "quality", "note": "garbled"},
                               UNDECIDED])  # fmt: skip
    assert rv.cmd_record(a) == 0
    got = decisions(w)
    assert [(d["document_id"], d["decision"]) for d in got] == [(ids[0], "approve"), (ids[1], "reject")]
    assert got[1]["reason"] == "[quality] garbled" and got[0]["reviewer"] == "Test Reviewer"
    assert "checklist:document_rights=true" in got[0]["evidence"]
    status = json.loads((rv.EVIDENCE / "review-status.json").read_text())
    assert status["undecided"] == 1 and not status["passed"]
    assert rv.cmd_record(a) == 0 and len(decisions(w)) == 2  # re-import is idempotent (append-only log)


@pytest.mark.parametrize(
    "bad",
    [
        {"checklist": {**ALL, "document_rights": False}, "decision": "approve"},  # unticked item
        {"checklist": {}, "decision": "reject", "reject_class": "quality", "note": ""},  # no note
        {"checklist": {}, "decision": "reject", "reject_class": "bogus", "note": "x"},  # bad class
        {"checklist": ALL, "decision": "maybe"},
    ],
)
def test_any_invalid_entry_records_nothing(work, tmp_path, bad):
    w, ids = work
    a = export(tmp_path, ids, [{"checklist": ALL, "decision": "approve"}, bad, UNDECIDED])
    assert rv.cmd_record(a) == 1 and decisions(w) == []


def test_reviewer_and_packet_must_match(work, tmp_path):
    w, ids = work
    entries = [{"checklist": ALL, "decision": "approve"}, UNDECIDED, UNDECIDED]
    a = export(tmp_path, ids, entries)
    a.reviewer = "Someone Else"
    assert rv.cmd_record(a) == 1
    assert rv.cmd_record(export(tmp_path, ids, entries, packet="0" * 64)) == 1
    assert decisions(w) == []


def test_draft_rule_refused_before_gate_passes(work):
    with pytest.raises(SystemExit, match="gate not passed"):
        rv.cmd_draft_rule(argparse.Namespace())
