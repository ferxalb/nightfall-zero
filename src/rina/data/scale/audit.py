"""Scalable snapshot audit (F3-B): exact normalised duplicates + MinHash-LSH near-duplicate pairs, verified by exact Jaccard.

Replaces the reference loader's O(n^2) audit (``rina.data.learning.packing.rows``, bounded to 5,000 documents) once validated against it
(``scripts/f3_audit_validate.py``, evidence in research/f3b/audit-validation.json). Differences from the reference, all deliberate:

* the MinHash signature is computed with NumPy but is BIT-IDENTICAL to ``rina.data.deduplication.dedup.MinHasher.signature`` (same
  hash family; the product ``a*x mod (2^61-1)`` is evaluated exactly with 31-bit limbs); equality is a unit test, not an assumption;
* document text is never held as shingle sets: only a signature (num_perm integers) is kept per document, candidate pairs are verified
  with exact word-5-shingle Jaccard recomputed from the text with a bounded LRU (``NearDupIndex.pairs``);
* LSH can miss pairs (recall < 1 is possible and is measured); it can never add a false pair (every returned pair is verified exactly).
  Buckets larger than ``MAX_BUCKET`` are counted and reported, never silently dropped.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping

from rina.data.deduplication.dedup import _P, normalized_key, shingles
from rina.data.scale.neardup import LSHConfig, NearDupIndex

try:  # NumPy is NOT a dependency of the locked environment (uv.lock is unchanged); the audit CLI/CI installs it explicitly.
    import numpy as np
except ImportError:  # pragma: no cover - exercised only where NumPy is absent
    np = None


def _mulmod_add(a: int, x, b: int):
    """(a*x + b) mod (2^61-1) for scalar a,b < 2^61 and a uint64 vector x < 2^61, exact (no 128-bit type needed)."""
    _MASK31, _MASK30, _P64 = np.uint64((1 << 31) - 1), np.uint64((1 << 30) - 1), np.uint64(_P)
    a0, a1 = np.uint64(a & ((1 << 31) - 1)), np.uint64(a >> 31)
    x0, x1 = x & _MASK31, x >> np.uint64(31)
    mid = a1 * x0 + a0 * x1  # < 2^62
    s = np.uint64(2) * (a1 * x1) + (mid >> np.uint64(30)) + ((mid & _MASK30) << np.uint64(31)) + a0 * x0 + np.uint64(b)
    s = (s & _P64) + (s >> np.uint64(61))  # 2^61 == 1 (mod P); s < 2^64 before this step
    s = (s & _P64) + (s >> np.uint64(61))
    return np.where(s >= _P64, s - _P64, s)


class FastMinHasher:
    """Same parameters as ``MinHasher(MinHashConfig(num_perm, bands, seed))``; signatures are identical tuples of ints."""

    def __init__(self, cfg: LSHConfig) -> None:
        from rina.data.deduplication.dedup import MinHashConfig, MinHasher

        if np is None:
            raise ImportError(
                "the scalable audit needs NumPy (pip install numpy); it is not part of the locked environment"
            )
        self.cfg = cfg
        self._ab = MinHasher(MinHashConfig(cfg.num_perm, cfg.bands, cfg.seed))._ab  # the reference's own parameters

    def signature(self, sh: Iterable[int]) -> tuple[int, ...]:
        x = np.fromiter(sh, dtype=np.uint64)
        if x.size == 0:
            return (0,) * self.cfg.num_perm
        x = x % np.uint64(_P)  # (a*x + b) mod P depends on x mod P only
        return tuple(int(_mulmod_add(a, x, b).min()) for a, b in self._ab)


def exact_duplicate_violations(rows: Iterable[Mapping]) -> list[tuple[str, str]]:
    """Normalised-duplicate document pairs that span splits (linear time; same rule as the reference)."""
    seen: dict[str, tuple[str, str]] = {}
    out = []
    for r in rows:
        key = normalized_key(r["text"])
        if key in seen and seen[key][1] != r["split"]:
            out.append((seen[key][0], r["document_id"]))
        seen.setdefault(key, (r["document_id"], r["split"]))
    return out


def near_duplicate_pairs(
    rows: list[Mapping],
    threshold: float = 0.8,
    cfg: LSHConfig | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """All document pairs with exact word-5-shingle Jaccard >= threshold among LSH candidates, with their exact Jaccard."""
    cfg = cfg or LSHConfig()
    hasher, index = FastMinHasher(cfg), NearDupIndex(cfg, threshold)
    text_of = {r["document_id"]: r["text"] for r in rows}
    for i, doc_id in enumerate(sorted(text_of)):
        index.add_signature(doc_id, hasher.signature(shingles(text_of[doc_id])))
        if progress:
            progress(i + 1, len(text_of))
    pairs, candidates = index.pairs(lambda d: shingles(text_of[d]))
    return {"pairs": sorted(pairs), "candidates_verified": candidates, "oversize_buckets": index.oversize_buckets, "documents": len(text_of), "threshold": threshold, "lsh": {"num_perm": cfg.num_perm, "bands": cfg.bands, "rows": cfg.rows, "seed": cfg.seed}}  # fmt: skip


def audit_rows(rows: list[Mapping], threshold: float = 0.8, cfg: LSHConfig | None = None, progress=None) -> dict:
    """The F3-B snapshot audit: ``ok`` iff no normalised duplicate and no near-duplicate pair spans splits."""
    split_of = {r["document_id"]: r["split"] for r in rows}
    exact = exact_duplicate_violations(rows)
    near = near_duplicate_pairs(rows, threshold, cfg, progress)
    cross = [p for p in near["pairs"] if split_of[p[0]] != split_of[p[1]]]
    by_split: dict[str, int] = defaultdict(int)
    for r in rows:
        by_split[r["split"]] += 1
    report = {
        "documents": len(rows),
        "documents_by_split": dict(sorted(by_split.items())),
        "exact_cross_split_pairs": exact,
        "near_pairs_total": len(near["pairs"]),
        "near_pairs_cross_split": cross,
        "candidates_verified": near["candidates_verified"],
        "oversize_buckets": near["oversize_buckets"],
        "threshold": threshold,
        "lsh": near["lsh"],
        "ok": not exact and not cross,
    }
    report["sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    return report
