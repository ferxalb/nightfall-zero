"""Benchmark/evaluation contamination: word n-gram overlap against a reference set."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

from rina.data.deduplication.dedup import normalize_for_dedup

NGRAM = 13  # a common convention for decontamination; not tuned here


def _grams(text: str, n: int) -> set[int]:
    w = normalize_for_dedup(text).split()
    return {
        int.from_bytes(hashlib.blake2b(" ".join(w[i : i + n]).encode(), digest_size=8).digest(), "big")
        for i in range(max(0, len(w) - n + 1))
    }


@dataclass(frozen=True)
class ContaminationResult:
    overlapping_ngrams: int
    total_ngrams: int

    @property
    def fraction(self) -> float:
        return self.overlapping_ngrams / self.total_ngrams if self.total_ngrams else 0.0


class ContaminationIndex:
    def __init__(self, reference_texts: Iterable[str], n: int = NGRAM) -> None:
        self.n = n
        self._index: set[int] = set()
        for t in reference_texts:
            self._index |= _grams(t, n)

    def scan(self, text: str) -> ContaminationResult:
        g = _grams(text, self.n)
        return ContaminationResult(len(g & self._index), len(g))
