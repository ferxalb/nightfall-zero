# ruff: noqa: E501
"""Corpus v2 batch A1: the owner's approval step (OWNER ONLY), from the committed technical review.

    PYTHONPATH=scripts:src:. python scripts/fi_corpus_a1.py                   # anyone: show what would be admitted / rejected
    PYTHONPATH=scripts:src:. python scripts/fi_corpus_a1.py --go --signer "Fernando Albornoz (owner)"   # OWNER ONLY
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--signer", default="")
    a = ap.parse_args()
    report, admitted, rejects, digest = plan()
    print(
        json.dumps(
            {
                "admitted_sources": sorted(admitted),
                "held_sources": report["held_sources"],
                "rejections": rejects,
                "report_sha256": digest,
            },
            indent=1,
        )
    )
    if not a.go:
        return 0
    res = fr.record_approval(
        fr.Paths(),
        signer=a.signer,
        statement="2026-12-04: 'Resuelve el corpus v2 por lotes elegibles. Prioriza la revisión y congelación de Tranche A, sin admitir documentos que no cumplan los requisitos.' and 'I add more data in very very rigorous terms and quality'",
        basis="Owner statement of 2026-12-04 plus the per-document technical review (review-a1/review-report.json): every sample document read for machine-generation markers and post-2022-11-30 dates, none found. Authorship basis: repository commit / publication / edition dates on or before 2022-11-30 (pre-generative-AI convention, not proof). Rights scope: United States only.",
        checklist=False,
        rejects=rejects,
        sources=admitted,
        defer_flagged=True,
        extra_evidence=[
            f"technical_review_report_sha256:{digest}",
            "technical_review:4 reviewer agents read every sample document (start/middle/end excerpts) + scripted scan of non-sample documents",
        ],
    )
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
