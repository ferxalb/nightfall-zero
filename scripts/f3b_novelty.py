# ruff: noqa: E501
"""How much of the quarantined F3-B acquisition is genuinely new? Scalable audit of candidates against the admitted F3-A corpus and each other.

Exact normalised duplicates and near duplicates (exact word-5-shingle Jaccard >= 0.8 among LSH candidates) are measured for every candidate against
(a) all 1,162 admitted F3-A documents of every split (this is an isolation/duplication audit, not an evaluation) and (b) the other candidates.
Quarantined text is only read; nothing is approved, written to a corpus, reviewed or frozen. Output: research/f3b/novelty.json (no text).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from rina.data.learning.tokenizer import Tokenizer
from rina.data.quality.checks import assess
from rina.data.scale.audit import audit_rows
from rina.data.scale.curate import curate_text

HF_DATA = Path("data/f3/hf/data")
SOURCES = (
    "pmc-oa-cloud",
    "govinfo-bills-118-scale",
    "cpython-docs-v3-10-0",
    "standard-ebooks-github",
    "python-peps-02d07ca",
    "python-devguide-7dcba58",
)
OUT = Path("research/f3b/novelty-v2.json")  # novelty.json (first F3-B session) is preserved unchanged


def main() -> int:
    rows = []
    for p in sorted(HF_DATA.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows.append(
                {
                    "document_id": r["document_id"],
                    "split": r["split"],
                    "text": r["text"],
                    "source_id": r["source_id"],
                    "origin": "admitted",
                }
            )
    admitted = len(rows)
    meta = {}
    for sid in SOURCES:
        cand = Path("data/f3") / sid / "candidates.jsonl"
        if not cand.is_file():
            continue
        for line in cand.read_text().splitlines():
            c = json.loads(line)
            if c["stage"] != "acquired" or not c.get("text_sha256"):
                continue
            text = (Path("data/f3") / sid / "extracted" / f"{c['text_sha256']}.txt").read_text(encoding="utf-8")
            try:
                text, _ = curate_text(text, sid)
            except ValueError:
                continue
            did = f"cand:{sid}:{c['text_sha256'][:16]}"
            rows.append(
                {"document_id": did, "split": "candidate", "text": text, "source_id": sid, "origin": "candidate"}
            )
            blocked = list(c.get("problems") or []) + [
                f"quality:{f.split('(')[0]}" for f in assess(text, len(text.encode())).failures
            ]
            meta[did] = {
                "source": sid,
                "domain": c["domain"],
                "chars": len(text),
                "bytes": len(text.encode()),
                "auto_blocked": blocked,
            }
    t0 = time.perf_counter()
    report = audit_rows(
        rows, 0.8, progress=lambda i, n: print(f"{i}/{n}", file=sys.stderr, flush=True) if i % 500 == 0 else None
    )
    seconds = time.perf_counter() - t0
    # audit_rows reports cross-split pairs only; candidates form their own "split", so a candidate/admitted or candidate/candidate pair appears
    # as cross-split iff the two sides differ. Candidate/candidate pairs share the split, so recompute them from the full pair list.
    from rina.data.scale.audit import near_duplicate_pairs

    near = near_duplicate_pairs(rows, 0.8)
    is_cand = {r["document_id"]: r["origin"] == "candidate" for r in rows}
    dup_of_admitted, dup_among_cand = set(), set()
    for a, b in near["pairs"]:
        if is_cand[a] and not is_cand[b]:
            dup_of_admitted.add(a)
        elif is_cand[b] and not is_cand[a]:
            dup_of_admitted.add(b)
        elif is_cand[a] and is_cand[b]:
            dup_among_cand.add(max(a, b))  # keep one, flag the other
    exact_flagged = {y for x, y in report["exact_cross_split_pairs"] if y in meta} | {
        x for x, y in report["exact_cross_split_pairs"] if x in meta
    }
    flagged = dup_of_admitted | dup_among_cand | exact_flagged
    by_source: dict = defaultdict(lambda: Counter())
    for did, m in meta.items():
        by_source[m["source"]]["candidates"] += 1
        by_source[m["source"]]["chars"] += m["chars"]
        if did in flagged:
            by_source[m["source"]]["flagged_duplicate"] += 1
            by_source[m["source"]]["flagged_chars"] += m["chars"]
    tok = Tokenizer(
        Path("data/f3/tokenizer-bpe8192"),
        Path("data/f3/snapshots/1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb"),
    )
    new_positions: Counter = Counter()
    new_by_domain: Counter = Counter()
    elig_by_domain: Counter = Counter()
    elig_by_source: Counter = Counter()
    block_reasons: Counter = Counter()
    for r in rows:
        if r["origin"] == "candidate" and r["document_id"] not in flagged:
            n = max(0, len(tok.encode(r["text"])) - 1)  # unique supervised positions of one document
            new_positions[r["source_id"]] += n
            new_by_domain[meta[r["document_id"]]["domain"]] += n
            blk = meta[r["document_id"]]["auto_blocked"]
            for b in blk:
                block_reasons[(r["source_id"], b.split("(")[0])] += 1
            if not blk:
                elig_by_domain[meta[r["document_id"]]["domain"]] += n
                elig_by_source[r["source_id"]] += n
    out = {
        "new_unique_supervised_positions_after_dedup": sum(new_positions.values()),
        "new_unique_supervised_positions_by_source": dict(new_positions),
        "new_unique_supervised_positions_by_domain": dict(new_by_domain),
        "new_and_no_automatic_problem_supervised_positions": sum(elig_by_domain.values()),
        "new_and_no_automatic_problem_by_domain": dict(elig_by_domain),
        "new_and_no_automatic_problem_by_source": dict(elig_by_source),
        "automatic_block_reasons_among_new": {f"{k[0]}:{k[1]}": v for k, v in sorted(block_reasons.items())},
        "admitted_documents_compared": admitted,
        "candidates": len(meta),
        "audit_seconds": seconds,
        "near_duplicate_threshold": 0.8,
        "candidates_near_duplicate_of_admitted": len(dup_of_admitted),
        "candidates_near_duplicate_of_another_candidate": len(dup_among_cand),
        "candidates_exact_normalised_duplicates": len(exact_flagged),
        "candidates_flagged_total": len(flagged),
        "candidates_new_after_dedup": len(meta) - len(flagged),
        "by_source": {k: dict(v) for k, v in sorted(by_source.items())},
        "oversize_lsh_buckets": near["oversize_buckets"],
        "note": "flagged candidates are NOT deleted or decided here; process/review/admission keep their own gates. Counts are before PII/quality/rights review.",
    }
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
