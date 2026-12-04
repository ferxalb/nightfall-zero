# ruff: noqa: E501
"""Corpus v2 batch A1: the owner's approval step (OWNER ONLY), from the committed technical review.

    PYTHONPATH=scripts:src:. python scripts/fi_corpus_a1.py                   # anyone: show what would be admitted / rejected
    python scripts/fi_corpus_a1.py --go --signer NAME --statement TEXT --not-synthetic-basis TEXT  # OWNER ONLY
    PYTHONPATH=scripts:src:. python scripts/fi_corpus_reconcile.py freeze     # then freeze v2 (v1 + A1)

The review (research/first-intelligence/corpus/review-a1/review-report.json, sha256 recorded in every decision) covers every
sample document of the 10 tranche-A sources plus a scripted defect scan of the non-sample documents of the admitted sources.
Admitted sources: ADMITTED. Held back (not admitted, stay candidates): report["held_sources"] with the reason for each.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path[:0] = ["scripts", "src", "."]
import fi_corpus_reconcile as fr  # noqa: E402

REPORT = Path("research/first-intelligence/corpus/review-a1/review-report.json")


def plan() -> tuple[dict, set[str], dict[str, str], str]:
    raw = REPORT.read_bytes()
    report = json.loads(raw)
    admitted = set(report["admitted_sources"])
    rejects = {}
    for r in report["decisions"]:
        if r["decision"] == "reject" and r["source_id"] in admitted:
            reason = r["reason"] if r["reason"].startswith("[") else "[other] " + r["reason"]
            rejects[r["document_id"]] = reason if len(reason) < 300 else reason[:297] + "..."
    return report, admitted, rejects, hashlib.sha256(raw).hexdigest()


def predict_a1_snapshot(paths: fr.Paths, proposed: list[dict]) -> str:
    """Reconstruct the v1 identity and expected A1 snapshot from stored metadata."""
    frozen = json.loads((paths.v1_evidence / "frozen" / "snapshot-manifest.json").read_text())
    records = {}
    for line in (paths.v1_evidence / "records.jsonl").read_text().splitlines():
        record = json.loads(line)
        records[record["document_id"]] = record
    v1_rows = [
        (
            d["document_id"],
            d["curated_sha256"],
            records[d["document_id"]]["split"],
            records[d["document_id"]]["family_id"],
        )
        for d in frozen["documents"]
    ]
    origin = {"schema_version": frozen["schema_version"], "config": frozen["filtering_and_split_config"],
              "documents": sorted(v1_rows)}  # fmt: skip
    if fr.digest_of(origin) != fr.V1:
        raise SystemExit("historical metadata does not reproduce the frozen v1 snapshot id")

    inventory = fr._inventory(paths)
    candidate_rows = [
        (d["document_id"], d["curated_sha256"], d["split"], inventory[d["document_id"]]["record"]["family_id"])
        for d in proposed
    ]
    return fr.predicted_snapshot_id(v1_rows + candidate_rows, fr.SnapshotConfig(allowed_licenses=fr.SUPPORTED_LICENSES))


def preview(paths: fr.Paths, report: dict, sources: set[str], rejects: dict[str, str], digest: str) -> dict:
    """List the exact proposed admissions and verify required technical review coverage."""
    draft, listed, deferred = fr.approval_selection(paths, rejects=rejects, sources=sources, defer_flagged=True)
    decisions = {r["document_id"]: r["decision"] for r in report["decisions"]}
    required = {d for d, entry in listed.items() if entry["must_decide_individually"]}
    if any(decisions.get(d) != ("reject" if d in rejects else "approve") for d in required):
        raise SystemExit("A1 technical review does not cover every required individual decision")
    proposed = [entry for d, entry in listed.items() if d not in rejects]
    source_deferred = [d for d in deferred if fr.draft_ids_source(draft, d) in sources]
    return {
        "status": "UNSIGNED",
        "proposed_sources": sorted(sources),
        "held_sources": report["held_sources"],
        "required_individual_reviews": len(required),
        "proposed_documents": len(proposed),
        "proposed_documents_by_split": dict(Counter(r["split"] for r in proposed)),
        "proposed_documents_sha256": fr.digest_of(proposed),
        "predicted_snapshot_id": predict_a1_snapshot(paths, proposed),
        "deferred_documents": len(source_deferred),
        "proposed_rejections": rejects,
        "technical_review_sha256": digest,
        "release_reference": draft["reference"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true", help="OWNER ONLY: record and sign the reviewed A1 list")
    ap.add_argument("--signer", default="")
    ap.add_argument("--statement", default="", help="owner's verbatim approval statement")
    ap.add_argument("--not-synthetic-basis", default="", help="owner's basis for finding the sources human-authored")
    a = ap.parse_args()
    report, proposed_sources, rejects, digest = plan()
    paths = fr.Paths()
    proposed = preview(paths, report, proposed_sources, rejects, digest)
    print(json.dumps(proposed, indent=2))
    if not a.go:
        return 0
    res = fr.record_approval(
        paths,
        signer=a.signer,
        statement=a.statement,
        basis=a.not_synthetic_basis,
        checklist=False,
        rejects=rejects,
        sources=proposed_sources,
        defer_flagged=True,
        extra_evidence=[f"technical_review_report_sha256:{digest}"],
        expected_snapshot_id=proposed["predicted_snapshot_id"],
    )
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
