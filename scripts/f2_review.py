"""F2 human review of the GovInfo BILLS-118 sample (ADR-0006), and the path to the first approved snapshot.

    python scripts/f2_review.py packet                      # build the offline review page (local only)
    python scripts/f2_review.py record --reviewer NAME FILE # import decisions exported from the page
    python scripts/f2_review.py status                      # progress + sample gate
    python scripts/f2_review.py draft-rule                  # after the gate passes: unsigned rule for the signer
    python scripts/f2_review.py freeze --rule SIGNED.yaml   # apply the signed rule, freeze, verify

This script never creates a decision, never signs a rule and never approves a document on its own. ``record``
imports only what a human entered, all-or-nothing. ``freeze`` requires a rule a human filled in and signed,
bound by hash to the exact decision log.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

from rina.data.acquisition.govinfo import US_GOV_RIGHTS_ID
from rina.data.provenance import DocumentRecord
from rina.data.provenance.family_rule import FamilyRule, apply_rule, parse_decisions, sample_gate
from rina.data.quality.checks import ReviewDecision, ReviewQueue
from rina.data.snapshots import SnapshotConfig, freeze_snapshot, verify_snapshot

WORK = Path("data/pilot/govinfo-bills-118")
EVIDENCE = Path("research/source-review/f2-govinfo-bills-118")
# RFC-001 section 4, made concrete for this family. Every item must be ticked by the reviewer to approve.
CHECKLIST = {
    "url_revision": "Official GovInfo URL opens and its package id (revision) matches",
    "us_gov_authorship": "Authored by Congress: Member or committee sponsor line, no outside author",
    "document_rights": "No third-party copyrighted material inserted in THIS document",
    "legends_retained": "GPO headers/legends retained in the extracted text",
    "no_personal_data": "No personal data beyond Members' names and official roles",
    "language_en": "English",
    "domain_legal": "Legal domain (bill/resolution text)",
    "not_synthetic": "No sign of generated text; a congressional document as introduced",
    "extraction_faithful": "Extracted text matches the official rendering (no loss or garbling)",
}
REJECT_CLASSES = ("rights", "authorship", "quality", "other")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def _sample() -> list[dict]:
    return _jsonl(WORK / "review-sample.jsonl")


def _packet_id(sample: list[dict]) -> str:
    return hashlib.sha256("\n".join(s["document_id"] for s in sample).encode()).hexdigest()


def cmd_packet(_: argparse.Namespace) -> int:
    sample = _sample()
    checks = {c["document_id"]: c for c in _jsonl(WORK / "provenance-checks.jsonl")}
    queue = {q["document_id"]: q for q in _jsonl(WORK / "review/queue.jsonl")}
    recs = {r["document_id"]: r for r in _jsonl(WORK / "records.jsonl")}
    docs = []
    for s in sample:
        d = s["document_id"]
        text = (WORK / "extracted" / f"{d}.txt").read_text(encoding="utf-8")
        if hashlib.sha256(text.encode()).hexdigest() != recs[d]["extracted_sha256"]:
            raise SystemExit(f"{d}: extracted text hash mismatch; refusing to build packet")
        docs.append(
            {
                "id": d,
                "pkg": s["package_id"],
                "url": s["url"],
                "official": f"https://www.govinfo.gov/app/details/{s['package_id']}",
                "raw": recs[d]["raw_sha256"],
                "ext": recs[d]["extracted_sha256"],
                "retrieved": recs[d]["retrieval_date"],
                "sponsor": checks[d].get("sponsor_line_candidate", "(none found: check the header)"),
                "problems": checks[d]["problems"],
                "flags": queue[d]["flags"],
                "metrics": {k: round(v, 3) for k, v in queue[d]["metrics"].items()},
                "text": text,
            }
        )
    pid = _packet_id(sample)
    page = (Path(__file__).parent / "f2_review_packet.html").read_text(encoding="utf-8")
    page = page.replace("__DATA__", json.dumps(docs).replace("<", "\\u003c"))
    page = page.replace("__CHECKLIST__", json.dumps(CHECKLIST)).replace("__PACKET__", pid)
    page = page.replace("__CLASSES__", json.dumps(REJECT_CLASSES))
    out = WORK / "review" / "packet.html"
    out.write_text(page, encoding="utf-8")
    print(f"{out} ({len(docs)} documents, packet {pid[:12]}). Open it in a browser; it makes no network requests.")
    return 0


def cmd_record(a: argparse.Namespace) -> int:
    src = Path(a.file).expanduser()
    if not src.is_file():
        found = sorted(Path("~/Downloads").expanduser().glob("f2-review-*.json"))
        hint = "\n  ".join(map(str, found)) or "none: decide documents in the packet, then 'Export decisions JSON'"
        print(f"no such file: {src}\nexports found in ~/Downloads:\n  {hint}", file=sys.stderr)
        return 2
    data = json.loads(src.read_text(encoding="utf-8"))
    sample = _sample()
    ids = {s["document_id"]: s for s in sample}
    reviewer = (data.get("reviewer") or "").strip()
    errs = []
    if not reviewer or reviewer != a.reviewer.strip():
        errs.append(f"reviewer in file ({reviewer!r}) must equal --reviewer ({a.reviewer!r})")
    if data.get("packet") != _packet_id(sample):
        errs.append("file was exported from a different packet")
    queue = ReviewQueue(WORK / "review")
    pending = set(queue.pending())
    new: list[ReviewDecision] = []
    skipped_undecided = skipped_done = 0
    for e in data.get("decisions", []):
        d, dec = e.get("document_id"), e.get("decision")
        if d not in ids:
            errs.append(f"{d}: not in the review sample")
            continue
        if dec is None:
            skipped_undecided += 1
            continue
        if d not in pending:
            skipped_done += 1  # already decided earlier; the log is append-only
            continue
        ticks = e.get("checklist", {})
        note = (e.get("note") or "").strip()
        ev = [f"checklist:{k}={str(bool(ticks.get(k))).lower()}" for k in CHECKLIST]
        ev += [f"url:{ids[d]['url']}", f"package:{ids[d]['package_id']}", f"packet:{data.get('packet')}"]
        if dec == "approve":
            if not all(ticks.get(k) is True for k in CHECKLIST):
                errs.append(f"{d}: approve requires every checklist item ticked")
                continue
            reason = "RFC-001 section 4 checklist confirmed item by item" + (f"; {note}" if note else "")
        elif dec == "reject":
            cls = e.get("reject_class")
            if cls not in REJECT_CLASSES or not note:
                errs.append(f"{d}: reject requires a class {REJECT_CLASSES} and a note")
                continue
            reason = f"[{cls}] {note}"
        else:
            errs.append(f"{d}: decision must be approve, reject or null")
            continue
        at = e.get("decided_at") or datetime.now(UTC).isoformat(timespec="seconds")
        new.append(
            ReviewDecision(document_id=d, decision=dec, reviewer=reviewer, reason=reason, evidence=ev, decided_at=at)
        )
    if errs:
        print("NOTHING RECORDED (all-or-nothing):\n  " + "\n  ".join(errs), file=sys.stderr)
        return 1
    for n in new:
        queue.decide(n)
    print(f"recorded {len(new)}; skipped {skipped_undecided} undecided, {skipped_done} already decided")
    return cmd_status(a)


def _gate() -> dict:
    log = WORK / "review" / "decisions.jsonl"
    decisions = parse_decisions(log.read_bytes()) if log.exists() else []
    return sample_gate([s["document_id"] for s in _sample()], decisions)


def cmd_status(_: argparse.Namespace) -> int:
    g = _gate()
    print(json.dumps(g, indent=2, sort_keys=True))
    (EVIDENCE / "review-status.json").write_text(json.dumps(g, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def cmd_draft_rule(_: argparse.Namespace) -> int:
    g = _gate()
    if not g["passed"]:
        raise SystemExit(f"sample gate not passed; no rule may be drafted: {json.dumps(g, sort_keys=True)}")
    manifest = json.loads((WORK / "sample-manifest.json").read_text(encoding="utf-8"))
    recs = _jsonl(WORK / "records.jsonl")
    versions = sorted({r["extraction_version"] for r in recs if r["extraction_version"]})
    if len(versions) != 1:
        raise SystemExit(f"expected one extraction version, found {versions}")
    log_sha = hashlib.sha256((WORK / "review" / "decisions.jsonl").read_bytes()).hexdigest()
    draft = {
        "rule_id": "govinfo-bills-118-introduced.v1",
        "source_id": manifest["source_id"],
        "family": manifest["frame_definition"],
        "frame_sha256": [f["sha256"] for f in manifest["frame_files"]],
        "seed": manifest["seed"],
        "extraction_version": versions[0],
        "sample_document_ids": [s["document_id"] for s in _sample()],
        "decision_log_sha256": log_sha,
        "license_id": US_GOV_RIGHTS_ID,  # owner decision D2
        "domain": "legal",  # owner decision D1
        "language": "en",
        "author": "",  # SIGNER: e.g. "United States Congress"
        "rights_evidence": [
            "17 U.S.C. 105 via https://www.govinfo.gov/about/policies (read 2026-12-02 UTC)",
            "GPO Bills XML User Guide: no restrictions on re-use of information in bills (read 2026-12-02 UTC)",
            "per-document third_party_rights_marker check passed",
        ],
        "authorship_evidence": ["GovInfo BILLS collection header '[Congressional Bills 118th Congress]'"],
        "not_synthetic_basis": "",  # SIGNER: your basis for asserting the family is not synthetic
        "signer": "",  # SIGNER
        "signed_on": "",  # SIGNER (ISO date)
    }
    out = WORK / "review" / "family-rule.DRAFT.yaml"
    head = "# UNSIGNED DRAFT (ADR-0006 step 7). Review every field, fill the blanks, save as a new file, then freeze.\n"
    out.write_text(head + yaml.safe_dump(draft, sort_keys=False, width=110), encoding="utf-8")
    print(out)
    return 0


def cmd_freeze(a: argparse.Namespace) -> int:
    rule = FamilyRule.model_validate(yaml.safe_load(Path(a.rule).read_text(encoding="utf-8")))
    records = [DocumentRecord.model_validate(r) for r in _jsonl(WORK / "records.jsonl")]
    checks = {c["document_id"]: c for c in _jsonl(WORK / "provenance-checks.jsonl")}
    flags = {q["document_id"]: q["flags"] for q in _jsonl(WORK / "review/queue.jsonl")}
    texts = {}
    for r in records:
        p = WORK / "extracted" / f"{r.document_id}.txt"
        if p.exists():
            texts[r.document_id] = p.read_text(encoding="utf-8")
    log = (WORK / "review" / "decisions.jsonl").read_bytes()
    approved, excluded = apply_rule(rule, records, checks, flags, texts, log)
    cfg = SnapshotConfig(allowed_licenses=frozenset({rule.license_id}))
    snap = freeze_snapshot(approved, {r.document_id: texts[r.document_id] for r in approved}, a.out, cfg)
    problems = verify_snapshot(snap)
    report = {"rule_id": rule.rule_id, "approved": len(approved), "excluded": excluded,
              "snapshot": str(snap), "verify_problems": problems}  # fmt: skip
    (EVIDENCE / "rule-application.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="f2_review")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("packet")
    r = sub.add_parser("record")
    r.add_argument("--reviewer", required=True)
    r.add_argument("file")
    sub.add_parser("status")
    sub.add_parser("draft-rule")
    f = sub.add_parser("freeze")
    f.add_argument("--rule", required=True)
    f.add_argument("--out", type=Path, default=Path("data/snapshots"))
    a = ap.parse_args()
    return {"packet": cmd_packet, "record": cmd_record, "status": cmd_status, "draft-rule": cmd_draft_rule,
            "freeze": cmd_freeze}[a.cmd](a)  # fmt: skip


if __name__ == "__main__":
    raise SystemExit(main())
