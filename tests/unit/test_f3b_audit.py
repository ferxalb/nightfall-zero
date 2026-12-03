"""Scalable audit: exact signature equality with the reference MinHasher and detection on test-only strings (never a corpus)."""

import random

import pytest

pytest.importorskip("numpy")

from rina.data.deduplication.dedup import MinHashConfig, MinHasher, brute_force_pairs, shingles
from rina.data.scale.audit import FastMinHasher, audit_rows, exact_duplicate_violations, near_duplicate_pairs
from rina.data.scale.neardup import LSHConfig, perturb


def _text(seed: int, words: int = 400) -> str:
    rng = random.Random(seed)  # noqa: S311
    return " ".join(f"w{rng.randrange(5000)}" for _ in range(words))


def test_fast_signature_is_bit_identical_to_reference():
    cfg = LSHConfig()
    ref, fast = MinHasher(MinHashConfig(cfg.num_perm, cfg.bands, cfg.seed)), FastMinHasher(cfg)
    rng = random.Random(7)  # noqa: S311
    cases = [frozenset([0]), frozenset([(1 << 64) - 1]), frozenset([(1 << 61) - 1, (1 << 61), (1 << 61) + 1]), frozenset(rng.getrandbits(64) for _ in range(500)), frozenset()]  # fmt: skip
    cases += [shingles(_text(s)) for s in range(3)]
    for sh in cases:
        assert fast.signature(sh) == ref.signature(sh)


def test_audit_finds_cross_split_near_and_exact_duplicates_and_accepts_clean_sets():
    base = {i: _text(i) for i in range(12)}
    rows = [{"document_id": f"d{i}", "split": "train", "text": t} for i, t in base.items()]
    assert audit_rows(rows)["ok"]
    rows.append({"document_id": "near", "split": "validation", "text": perturb(base[3], 0.02, 1)})
    rows.append({"document_id": "exact", "split": "test", "text": base[5].upper() + "!"})
    rep = audit_rows(rows)
    assert not rep["ok"]
    assert ("d3", "near") in rep["near_pairs_cross_split"] and rep["exact_cross_split_pairs"] == [("d5", "exact")]
    assert exact_duplicate_violations(rows) == [("d5", "exact")]


def test_lsh_pairs_equal_exact_reference_on_a_small_set():
    base = {f"b{i}": _text(i) for i in range(10)}
    docs = dict(base)
    for j, rate in enumerate((0.02, 0.05, 0.1)):
        docs[f"b{j}~v"] = perturb(base[f"b{j}"], rate, j)
    rows = [{"document_id": k, "split": "train", "text": v} for k, v in docs.items()]
    got = set(map(tuple, near_duplicate_pairs(rows, 0.8)["pairs"]))
    truth = brute_force_pairs({k: shingles(v) for k, v in docs.items()}, 0.8)
    assert got == truth and truth


def test_bad_lsh_config_rejected():
    with pytest.raises(ValueError):
        LSHConfig(num_perm=128, bands=30)
