"""Scalable near-duplicate detection: streaming MinHash + banded LSH, verified by exact Jaccard.

The pairs returned are exactly those whose exact word-5-shingle Jaccard is >= threshold *among LSH candidates*, so LSH
affects recall only, never precision (same contract as ``rina.data.deduplication.dedup.lsh_pairs``). Memory is O(documents x
num_perm); document text is re-read from disk for verification (bounded LRU) and never held in bulk.
Recall is measured against the exact quadratic reference ``brute_force_pairs`` on a bounded sample (``measure_recall``).
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import combinations

from rina.data.deduplication.dedup import MinHashConfig, MinHasher, brute_force_pairs, jaccard, shingles

MAX_BUCKET = 200  # larger buckets are boilerplate-like; they are counted and reported, not expanded quadratically


@dataclass(frozen=True)
class LSHConfig:
    num_perm: int = 128
    bands: int = (
        32  # 32 bands x 4 rows: P(candidate | J=0.8) ~ 1.0, P(candidate | J=0.5) ~ 0.87 (verified exactly anyway)
    )
    seed: int = 1337

    def __post_init__(self) -> None:
        if self.num_perm % self.bands:
            raise ValueError("num_perm must be divisible by bands")

    @property
    def rows(self) -> int:
        return self.num_perm // self.bands


class NearDupIndex:
    """Incremental index; ``add`` streams documents, ``pairs`` verifies candidates with exact Jaccard."""

    def __init__(self, cfg: LSHConfig | None = None, threshold: float = 0.8) -> None:
        cfg = cfg or LSHConfig()
        self.cfg, self.threshold = cfg, threshold
        # the verified reference hasher is reused unchanged (pure Python: O(num_perm x shingles) per document)
        self.hasher = MinHasher(MinHashConfig(cfg.num_perm, cfg.bands, cfg.seed))
        self.buckets: dict[tuple, list[str]] = defaultdict(list)
        self.oversize_buckets = 0

    def add(self, doc_id: str, sh: frozenset[int]) -> None:
        self.add_signature(doc_id, self.hasher.signature(sh))

    def add_signature(self, doc_id: str, sig: tuple[int, ...]) -> None:
        for key in self.hasher.band_keys(sig):
            self.buckets[key].append(doc_id)  # key = (band index, band values): memory O(documents x bands)

    def candidates(self) -> set[tuple[str, str]]:
        out: set[tuple[str, str]] = set()
        self.oversize_buckets = 0
        for ids in self.buckets.values():
            if len(ids) < 2:
                continue
            if len(ids) > MAX_BUCKET:
                self.oversize_buckets += 1
                continue
            out.update(combinations(sorted(set(ids)), 2))
        return out

    def pairs(self, shingle_of: Callable[[str], frozenset[int]]) -> tuple[set[tuple[str, str]], int]:
        cache: OrderedDict[str, frozenset[int]] = OrderedDict()

        def get(d: str) -> frozenset[int]:
            if d in cache:
                cache.move_to_end(d)
                return cache[d]
            cache[d] = shingle_of(d)
            if len(cache) > 64:
                cache.popitem(last=False)
            return cache[d]

        cands = self.candidates()
        return {p for p in cands if jaccard(get(p[0]), get(p[1])) >= self.threshold}, len(cands)


def scalable_pairs(
    shingle_sets: Mapping[str, frozenset[int]], threshold: float, cfg: LSHConfig | None = None
) -> tuple[set[tuple[str, str]], int]:
    idx = NearDupIndex(cfg or LSHConfig(), threshold)
    for d in sorted(shingle_sets):
        idx.add(d, shingle_sets[d])
    return idx.pairs(lambda d: shingle_sets[d])


def perturb(text: str, rate: float, salt: int) -> str:
    """Deterministic word-level edits for MEASUREMENT ONLY (never written to a corpus directory)."""
    words, out = text.split(" "), []
    for i, w in enumerate(words):
        u = ((i * 2654435761 + salt * 40503) & 0xFFFFFFFF) / 2**32
        if u < rate / 2:
            continue  # delete
        out.append("xq" + w if u < rate else w)  # replace
    return " ".join(out)


def measure_recall(
    base_texts: Mapping[str, str],
    thresholds: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9),
    rates: tuple[float, ...] = (0.02, 0.05, 0.1, 0.2),
    configs: tuple[LSHConfig, ...] | None = None,
    n_variant_bases: int = 40,
) -> dict:
    """Recall of the scalable index against the exact reference on a bounded sample plus test-only perturbed variants."""
    configs = configs or (LSHConfig(bands=16), LSHConfig(bands=32))
    docs = dict(base_texts)
    ids = sorted(docs)
    for j, d in enumerate(ids[:n_variant_bases]):
        for k, r in enumerate(rates):
            docs[f"{d}~v{k}"] = perturb(docs[d], r, j * 10 + k)
    sh = {d: shingles(t) for d, t in docs.items()}
    report: dict = {"documents": len(docs), "natural_documents": len(base_texts), "test_only_variants": len(docs) - len(base_texts), "by_threshold": {}}  # fmt: skip
    base_pairs = brute_force_pairs(sh, min(thresholds))  # the existing exact quadratic reference (computed once)
    exact = {p: jaccard(sh[p[0]], sh[p[1]]) for p in base_pairs}
    cand_j: dict[str, tuple[dict[tuple[str, str], float], int]] = {}
    for cfg in configs:  # index once per configuration; every candidate pair is verified with the exact Jaccard once
        idx = NearDupIndex(cfg, 0.0)
        for d in sorted(sh):
            idx.add(d, sh[d])
        cands = idx.candidates()
        cand_j[f"bands{cfg.bands}x{cfg.rows}"] = ({p: jaccard(sh[p[0]], sh[p[1]]) for p in cands}, len(cands))
    for t in thresholds:
        truth = {p for p, j in exact.items() if j >= t}
        row: dict = {"exact_pairs": len(truth)}
        for name, (jac, ncand) in cand_j.items():
            got = {p for p, j in jac.items() if j >= t}
            row[name] = {
                "found": len(got & truth), "recall": 1.0 if not truth else len(got & truth) / len(truth),
                "false_pairs": len(got - truth), "candidates_verified": ncand,
            }  # fmt: skip
        report["by_threshold"][str(t)] = row
    return report
