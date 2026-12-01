"""Dedup/contamination evaluation on AUTHENTIC local text (CPython stdlib sources, three editions).

NOT a corpus: files are read in memory, only aggregate statistics are written. Purpose: measure the
current MinHash-LSH and the 0.8-Jaccard / 13-gram conventions against exact comparison on real
documents, incl. code, short files, license boilerplate and alternate editions (same module across
Python versions = ground-truth 'same work, different edition').
Usage: python -I eval_dedup.py <root1> <root2> <root3> > results.json   (roots = stdlib dirs)
"""

import hashlib
import json
import resource
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

sys.path.insert(0, "src")
from rina.data.contamination.scan import ContaminationIndex  # noqa: E402
from rina.data.deduplication.dedup import (  # noqa: E402
    MinHashConfig,
    brute_force_pairs,
    jaccard,
    lsh_pairs,
    normalize_for_dedup,
    shingles,
)

N_RELPATHS = 120
roots = [Path(a) for a in sys.argv[1:]]
SKIP = ("site-packages", "__pycache__", "lib2to3", "idlelib", "test/", "tests/", "turtledemo", "ensurepip")


def listing(root):
    return {
        str(p.relative_to(root)): p
        for p in root.rglob("*.py")
        if not any(s in str(p) for s in SKIP) and p.stat().st_size < 60_000
    }


per_root = [listing(r) for r in roots]
common = sorted(set.union(*[set(d) for d in per_root]), key=lambda s: hashlib.sha256(s.encode()).hexdigest())[
    :N_RELPATHS
]
docs, rel_of, ver_of, text_of = {}, {}, {}, {}
for ri, d in enumerate(per_root):
    for rel in common:
        if rel in d:
            did = f"v{ri}:{rel}"
            t = d[rel].read_text(encoding="utf-8", errors="replace")
            docs[did] = shingles(t)
            rel_of[did], ver_of[did], text_of[did] = rel, ri, t
ids = sorted(docs)
words = {i: len(normalize_for_dedup(text_of[i]).split()) for i in ids}
res = {
    "n_docs": len(ids),
    "n_relpaths": len(common),
    "docs_per_edition": Counter(ver_of.values()),
    "word_count_quartiles": [sorted(words.values())[int(len(ids) * q)] for q in (0.25, 0.5, 0.75)],
}

# exact reference at each threshold
t0 = time.perf_counter()
sims = {}
from itertools import combinations  # noqa: E402

for a, b in combinations(ids, 2):
    sims[(a, b)] = jaccard(docs[a], docs[b])
res["exact_all_pairs_seconds"] = round(time.perf_counter() - t0, 2)
res["n_pairs_compared"] = len(sims)
edition_pairs = {p for p in sims if rel_of[p[0]] == rel_of[p[1]]}  # same module, different edition
res["edition_pairs_ground_truth"] = len(edition_pairs)

# threshold sensitivity (exact)
sens = []
for th in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0):
    pairs = {p for p, s in sims.items() if s >= th}
    cross_rel = [
        p for p in pairs if rel_of[p[0]] != rel_of[p[1]]
    ]  # similar but different module: boilerplate/short/forks
    sens.append(
        {
            "threshold": th,
            "pairs": len(pairs),
            "edition_pair_recall": round(len(pairs & edition_pairs) / len(edition_pairs), 4),
            "pairs_between_different_modules": len(cross_rel),
            "share_of_pairs_that_are_different_modules": round(len(cross_rel) / len(pairs), 4) if pairs else None,
        }
    )
res["threshold_sensitivity"] = sens

# short-document / boilerplate failure modes at 0.8
p08 = {p for p, s in sims.items() if s >= 0.8}
cross = [p for p in p08 if rel_of[p[0]] != rel_of[p[1]]]
res["cross_module_pairs_at_0.8"] = {
    "count": len(cross),
    "median_words": sorted(min(words[a], words[b]) for a, b in cross)[len(cross) // 2] if cross else None,
    "share_with_min_words_lt_50": round(sum(min(words[a], words[b]) < 50 for a, b in cross) / len(cross), 4)
    if cross
    else None,
    "examples": [[rel_of[a], rel_of[b], round(sims[(a, b)], 3), min(words[a], words[b])] for a, b in sorted(cross)[:8]],
}
res["docs_under_13_words"] = sum(w < 13 for w in words.values())
res["docs_under_5_words"] = sum(w < 5 for w in words.values())
# edition pairs MISSED at 0.8 by exact Jaccard (alternate-edition failure mode)
missed = sorted(edition_pairs - p08, key=lambda p: sims[p])
res["edition_pairs_below_0.8"] = {
    "count": len(missed),
    "lowest_5": [[rel_of[a], ver_of[a], ver_of[b], round(sims[(a, b)], 3)] for a, b in missed[:5]],
}
res["edition_similarity_deciles"] = [
    round(sorted(sims[p] for p in edition_pairs)[int(len(edition_pairs) * q)], 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
]

# LSH vs exact: signatures computed ONCE per config (the dominant cost); candidates verified against exact sims
from collections import defaultdict  # noqa: E402
from rina.data.deduplication.dedup import MinHasher  # noqa: E402

lsh = []
for cfg in (
    MinHashConfig(128, 16),
    MinHashConfig(128, 32),
    MinHashConfig(128, 8),
    MinHashConfig(256, 32),
    MinHashConfig(256, 64),
):
    tracemalloc.start()
    t0 = time.perf_counter()
    hasher = MinHasher(cfg)
    buckets = defaultdict(list)
    for d in ids:
        for key in hasher.band_keys(hasher.signature(docs[d])):
            buckets[key].append(d)
    cands = set()
    for b_ in buckets.values():
        cands.update(combinations(b_, 2))
    dt = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    for th in (0.6, 0.8, 0.9):
        truth = {p for p, s_ in sims.items() if s_ >= th}
        got = {p for p in cands if sims[p] >= th}  # same verify step as lsh_pairs
        lsh.append(
            {
                "num_perm": cfg.num_perm,
                "bands": cfg.bands,
                "rows": cfg.rows,
                "approx_s_curve_50pct": round(cfg.approx_threshold, 3),
                "threshold": th,
                "truth_pairs": len(truth),
                "candidates": len(cands),
                "found": len(got),
                "recall": round(len(truth & got) / len(truth), 4) if truth else None,
                "precision_after_verify": round(len(truth & got) / len(got), 4) if got else None,
                "candidate_precision_before_verify": round(len({p for p in cands if sims[p] >= th}) / len(cands), 4)
                if cands
                else None,
                "sig_and_bucket_seconds": round(dt, 2),
                "peak_mib": round(peak / 2**20, 1),
            }
        )
res["lsh_vs_exact"] = lsh
res["total_possible_pairs"] = len(ids) * (len(ids) - 1) // 2

# contamination n-gram sensitivity: reference = oldest edition, scan = newest edition of same modules
ref_ids = [i for i in ids if ver_of[i] == 0]
scan_ids = [i for i in ids if ver_of[i] == max(ver_of.values()) and f"v0:{rel_of[i]}" in docs]
cont = []
for n in (5, 8, 13, 20, 30):
    idx = ContaminationIndex([text_of[i] for i in ref_ids], n=n)
    fr = [idx.scan(text_of[i]) for i in scan_ids]
    cont.append(
        {
            "n": n,
            "docs_scanned": len(fr),
            "docs_with_zero_ngrams": sum(r.total_ngrams == 0 for r in fr),
            "docs_flagged_any_overlap": sum(r.overlapping_ngrams > 0 for r in fr),
            "docs_flagged_ge_50pct": sum(r.fraction >= 0.5 for r in fr),
        }
    )
# negative control: unrelated different-module pairs should not be flagged at n=13
res["contamination_by_n_reference_edition0_vs_newest_edition"] = cont
res["peak_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)  # macOS: bytes
print(json.dumps(res, indent=1, default=int))
