import random

from rina.data.contamination.scan import ContaminationIndex
from rina.data.deduplication.dedup import (
    MinHashConfig,
    assign_split,
    brute_force_pairs,
    build_families,
    exact_key,
    lsh_pairs,
    lsh_recall,
    normalized_key,
    shingles,
    split_leakage,
    threshold_sensitivity,
)

WORDS = [f"w{i}" for i in range(400)]


def doc(rng, n=300):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def corpus(seed=0, n=40):
    rng = random.Random(seed)
    docs = {f"d{i:03d}": doc(rng) for i in range(n)}
    base = docs["d000"].split()
    docs["near_a"] = " ".join(base[:290] + ["x1", "x2", "x3"])  # ~97% overlap
    docs["near_b"] = " ".join(base[5:])  # shifted
    return docs


def test_exact_and_normalized_keys():
    assert exact_key(b"a") != exact_key(b"A")
    assert normalized_key("Hello,   World!") == normalized_key("hello world")
    assert normalized_key("hello world") != normalized_key("hello there")


def test_near_dup_found_and_unrelated_not():
    sh = {k: shingles(v) for k, v in corpus().items()}
    pairs = lsh_pairs(sh, 0.8)
    assert ("d000", "near_a") in pairs
    assert not any("d001" in p for p in pairs)


def test_lsh_is_deterministic_and_matches_exact_on_sample():
    sh = {k: shingles(v) for k, v in corpus().items()}
    assert lsh_pairs(sh) == lsh_pairs(sh)
    assert lsh_pairs(sh) <= brute_force_pairs(sh)  # verified: no false positives
    assert lsh_recall(sh, 0.8) == 1.0  # on this bounded synthetic-for-test sample
    assert MinHashConfig().approx_threshold < 0.8


def test_threshold_sensitivity_monotone():
    sh = {k: shingles(v) for k, v in corpus().items()}
    s = threshold_sensitivity(sh)
    pairs = [s[t]["pairs"] for t in sorted(s)]
    assert pairs == sorted(pairs, reverse=True)


def test_families_group_transitively_and_manually():
    fam = build_families(["a", "b", "c", "d", "e"], {("a", "b"), ("b", "c")}, {"d": "work1", "e": "work1"})
    assert fam["a"] == fam["b"] == fam["c"] == "a" and fam["d"] == fam["e"] == "d"


def test_family_split_has_no_leakage():
    ids = [f"doc{i}" for i in range(200)]
    pairs = {(ids[i], ids[i + 1]) for i in range(0, 198, 2)}
    fam = build_families(ids, pairs)
    splits = {d: assign_split(f) for d, f in fam.items()}
    assert split_leakage(fam, splits) == {}
    assert {"train", "validation", "test"} <= set(splits.values())
    assert split_leakage(fam, {**splits, ids[1]: "test" if splits[ids[0]] != "test" else "train"})


def test_contamination_detects_overlap():
    bench = "the quick brown fox jumps over the lazy dog near the quiet river bank today " * 2
    idx = ContaminationIndex([bench], n=8)
    assert idx.scan("intro words " + bench).fraction > 0.5
    assert (
        idx.scan("completely unrelated sentence about numerical linear algebra and optimisation methods").fraction
        == 0.0
    )
