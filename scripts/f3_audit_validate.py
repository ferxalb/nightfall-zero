"""Validate the scalable snapshot audit against the exact quadratic reference on the F3-A frozen snapshot (1,162 documents).

Runs on CPU, reads only the frozen snapshot (all splits are needed to audit isolation; nothing is trained on or tokenized here).
Perturbed variants are built in memory for MEASUREMENT ONLY and never written. Writes research/f3b/audit-validation.json.
"""

from __future__ import annotations

import json
import sys
import time
from itertools import combinations
from pathlib import Path

from rina.data.deduplication.dedup import MinHashConfig, MinHasher, jaccard, shingles
from rina.data.scale.audit import FastMinHasher, audit_rows
from rina.data.scale.neardup import LSHConfig, NearDupIndex, perturb
from rina.data.snapshots import load_snapshot, verify_snapshot

SNAPSHOT = Path("data/f3/snapshots/1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb")
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
OUT = Path("research/f3b/audit-validation.json")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def main() -> int:
    problems = verify_snapshot(SNAPSHOT)
    rows = sorted(load_snapshot(SNAPSHOT).to_pylist(), key=lambda r: r["document_id"])
    split_of = {r["document_id"]: r["split"] for r in rows}
    report: dict = {"snapshot": SNAPSHOT.name, "verify_snapshot_problems": problems, "documents": len(rows)}
    cfg = LSHConfig()  # 128 permutations, 32 bands x 4 rows, seed 1337 (unchanged defaults)

    log("scalable audit (numpy signatures + LSH, exact verification)")
    t0 = time.perf_counter()
    audit = audit_rows(rows, 0.5, cfg)  # threshold 0.5 so every higher threshold is a subset
    report["scalable"] = {"seconds": time.perf_counter() - t0, "seconds_per_document": (time.perf_counter() - t0) / len(rows), "audit_at_0.5": {k: v for k, v in audit.items() if k != "near_pairs_cross_split"}, "cross_split_pairs_at_0.5": len(audit["near_pairs_cross_split"])}  # fmt: skip
    near = NearDupIndex(cfg, 0.5)
    hasher = FastMinHasher(cfg)
    for r in rows:
        near.add_signature(r["document_id"], hasher.signature(shingles(r["text"])))
    by_text = {r["document_id"]: r["text"] for r in rows}
    all_found, _ = near.pairs(lambda d: shingles(by_text[d]))
    log(f"scalable pairs >= 0.5: {len(all_found)}")

    log("exact quadratic reference (reference shingles + brute force at 0.5; the slow part)")
    t0 = time.perf_counter()
    sh = {r["document_id"]: shingles(r["text"]) for r in rows}
    exact = {}
    for a, b in combinations(sorted(sh), 2):
        j = jaccard(sh[a], sh[b])
        if j >= 0.5:
            exact[(a, b)] = j
    report["reference"] = {"seconds": time.perf_counter() - t0, "pairs_ge_0.5": len(exact)}
    report["comparison"] = {}
    for t in THRESHOLDS:
        truth = {p for p, j in exact.items() if j >= t}
        got = {p for p in all_found if p in exact and exact[p] >= t}
        extra = {p for p in all_found if p not in exact and jaccard(sh[p[0]], sh[p[1]]) >= t}
        report["comparison"][str(t)] = {"reference_pairs": len(truth), "scalable_found": len(got), "recall": 1.0 if not truth else len(got) / len(truth), "scalable_false_pairs": len(extra), "reference_cross_split": sum(split_of[a] != split_of[b] for a, b in truth)}  # fmt: skip
    report["reference_pairs_ge_0.8"] = sorted([list(p), exact[p]] for p in exact if exact[p] >= 0.8)

    log("signature equality with the reference MinHasher on 12 real documents")
    ref = MinHasher(MinHashConfig(cfg.num_perm, cfg.bands, cfg.seed))
    sample = [r["document_id"] for r in rows][:: max(1, len(rows) // 12)][:12]
    report["signature_equality"] = {"documents": len(sample), "all_identical": all(ref.signature(sh[d]) == hasher.signature(sh[d]) for d in sample)}  # fmt: skip

    log("perturbed-variant recall (measurement only, in memory)")
    bases = sorted(by_text)[:: max(1, len(rows) // 40)][:40]
    rates = (0.02, 0.05, 0.1, 0.2)
    index = NearDupIndex(cfg, 0.0)
    variants = {}
    for j, d in enumerate(bases):
        index.add_signature(d, hasher.signature(sh[d]))
        for k, rate in enumerate(rates):
            vid = f"{d}~v{k}"
            variants[vid] = (d, rate, shingles(perturb(by_text[d], rate, j * 10 + k)))
            index.add_signature(vid, hasher.signature(variants[vid][2]))
    cands = index.candidates()
    table: dict = {}
    for vid, (base, rate, vs) in variants.items():
        j = jaccard(sh[base], vs)
        key = f"rate{rate}"
        e = table.setdefault(
            key,
            {
                "variants": 0,
                "found_candidate": 0,
                "mean_exact_jaccard": 0.0,
                "variants_jaccard_ge_0.8": 0,
                "found_among_ge_0.8": 0,
            },
        )
        e["variants"] += 1
        e["mean_exact_jaccard"] += j / len(bases)
        hit = tuple(sorted((base, vid))) in cands
        e["found_candidate"] += hit
        if j >= 0.8:
            e["variants_jaccard_ge_0.8"] += 1
            e["found_among_ge_0.8"] += hit
    report["perturbed_variant_recall"] = table
    report["extrapolation"] = {"documents_for_40M_positions_est": 7000, "scalable_seconds_est": report["scalable"]["seconds_per_document"] * 7000, "reference_pair_count_at_7000_docs": 7000 * 6999 // 2, "reference_seconds_est": report["reference"]["seconds"] * (7000 * 6999) / (len(rows) * (len(rows) - 1))}  # fmt: skip
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    log(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
