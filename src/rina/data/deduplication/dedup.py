"""Exact, normalised and near-duplicate detection; document families; splits.

Near-duplicate retrieval uses deterministic MinHash + banded LSH, but every
candidate pair is *verified* with exact Jaccard similarity on word shingles, so
LSH only affects recall, never precision. ``brute_force_pairs`` provides the
exact reference used to measure LSH recall on bounded samples. The default
threshold (0.8) is a convention, not an optimum; use ``threshold_sensitivity``.
"""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations

_P = (1 << 61) - 1


def normalize_for_dedup(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).casefold()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def exact_key(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalized_key(text: str) -> str:
    return hashlib.sha256(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def shingles(text: str, k: int = 5) -> frozenset[int]:
    words = normalize_for_dedup(text).split()
    if len(words) < k:
        words = words + [""] * (k - len(words))
    return frozenset(
        int.from_bytes(hashlib.blake2b(" ".join(words[i : i + k]).encode(), digest_size=8).digest(), "big")
        for i in range(len(words) - k + 1)
    )


def jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


@dataclass(frozen=True)
class MinHashConfig:
    num_perm: int = 128
    bands: int = 16  # bands * rows must equal num_perm
    seed: int = 1337

    def __post_init__(self) -> None:
        if self.num_perm % self.bands:
            raise ValueError("num_perm must be divisible by bands")

    @property
    def rows(self) -> int:
        return self.num_perm // self.bands

    @property
    def approx_threshold(self) -> float:
        """Jaccard at which a pair becomes ~50% likely to share a band."""
        return (1.0 / self.bands) ** (1.0 / self.rows)


class MinHasher:
    def __init__(self, cfg: MinHashConfig = MinHashConfig()) -> None:
        rng = random.Random(cfg.seed)  # noqa: S311 - deterministic hash seeds, not security
        self.cfg = cfg
        self._ab = [(rng.randrange(1, _P), rng.randrange(0, _P)) for _ in range(cfg.num_perm)]

    def signature(self, sh: frozenset[int]) -> tuple[int, ...]:
        if not sh:
            return (0,) * self.cfg.num_perm
        return tuple(min((a * x + b) % _P for x in sh) for a, b in self._ab)

    def band_keys(self, sig: tuple[int, ...]) -> list[tuple[int, tuple[int, ...]]]:
        r = self.cfg.rows
        return [(i, sig[i * r : (i + 1) * r]) for i in range(self.cfg.bands)]


def lsh_pairs(
    shingle_sets: Mapping[str, frozenset[int]], threshold: float = 0.8, cfg: MinHashConfig = MinHashConfig()
) -> set[tuple[str, str]]:
    """Verified near-duplicate pairs (sorted id tuples) via MinHash LSH."""
    hasher = MinHasher(cfg)
    buckets: dict[tuple[int, tuple[int, ...]], list[str]] = defaultdict(list)
    for doc_id in sorted(shingle_sets):
        for key in hasher.band_keys(hasher.signature(shingle_sets[doc_id])):
            buckets[key].append(doc_id)
    candidates: set[tuple[str, str]] = set()
    for ids in buckets.values():
        candidates.update(combinations(ids, 2))
    return {p for p in candidates if jaccard(shingle_sets[p[0]], shingle_sets[p[1]]) >= threshold}


def brute_force_pairs(shingle_sets: Mapping[str, frozenset[int]], threshold: float = 0.8) -> set[tuple[str, str]]:
    """Exact O(n^2) reference; use only on bounded samples."""
    return {
        (a, b)
        for a, b in combinations(sorted(shingle_sets), 2)
        if jaccard(shingle_sets[a], shingle_sets[b]) >= threshold
    }


def lsh_recall(
    shingle_sets: Mapping[str, frozenset[int]], threshold: float = 0.8, cfg: MinHashConfig = MinHashConfig()
) -> float:
    truth = brute_force_pairs(shingle_sets, threshold)
    return 1.0 if not truth else len(truth & lsh_pairs(shingle_sets, threshold, cfg)) / len(truth)


def threshold_sensitivity(
    shingle_sets: Mapping[str, frozenset[int]], thresholds: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9)
) -> dict[float, dict[str, int]]:
    """Pair and family counts per threshold (exact), to expose threshold dependence."""
    out = {}
    for t in thresholds:
        pairs = brute_force_pairs(shingle_sets, t)
        fams = build_families(list(shingle_sets), pairs)
        out[t] = {"pairs": len(pairs), "families": len(set(fams.values()))}
    return out


def build_families(
    doc_ids: list[str], pairs: set[tuple[str, str]], manual_groups: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Union-find. Returns doc_id -> family_id (smallest member id; deterministic).

    ``manual_groups`` maps doc_id -> group key (e.g. same work, different edition
    or mirror); documents sharing a key are forced into one family.
    """
    parent = {d: d for d in doc_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for a, b in pairs:
        union(a, b)
    first: dict[str, str] = {}
    for d in sorted(manual_groups or {}):
        if d in parent:
            union(first.setdefault(manual_groups[d], d), d)  # type: ignore[index]
    return {d: find(d) for d in doc_ids}


def assign_split(family_id: str, ratios: tuple[float, float, float] = (0.9, 0.05, 0.05), salt: str = "rfc-001") -> str:
    """Deterministic family-level split. Ratios are configuration, not findings."""
    if abs(sum(ratios) - 1.0) > 1e-9 or min(ratios) < 0:
        raise ValueError("ratios must be non-negative and sum to 1")
    u = int.from_bytes(hashlib.sha256(f"{salt}:{family_id}".encode()).digest()[:8], "big") / 2**64
    if u < ratios[0]:
        return "train"
    return "validation" if u < ratios[0] + ratios[1] else "test"


def split_leakage(families: Mapping[str, str], splits: Mapping[str, str]) -> dict[str, set[str]]:
    """Families that span more than one split (must be empty before freezing)."""
    seen: dict[str, set[str]] = defaultdict(set)
    for doc, fam in families.items():
        seen[fam].add(splits[doc])
    return {f: s for f, s in seen.items() if len(s) > 1}
