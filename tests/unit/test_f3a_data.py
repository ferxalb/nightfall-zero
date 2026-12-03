"""F3-A data helpers (no torch): memoising tokenizer, exact per-domain target attribution, exposure simulation.

Strings below are test-only fixtures and never enter a corpus."""

from collections import Counter

import pytest

from rina.data.learning import fast
from rina.data.learning.packing import pack

ALPHABET = "abcdefghijklmnopqrstuvwxyz \n."
TO_ID = {c: i + 3 for i, c in enumerate(ALPHABET)}
FROM_ID = {i: c for c, i in TO_ID.items()}


class FakeTokenizer:
    pad_id = 0

    def __init__(self):
        self.sp = type("SP", (), {"unk_id": staticmethod(lambda: 1)})()
        self.manifest = {}
        self.calls = Counter()

    def encode(self, text):
        self.calls["encode"] += 1
        return [TO_ID[c] for c in text]

    def decode(self, ids):
        self.calls["decode"] += 1
        return "".join(FROM_ID[i] for i in ids)

    def token_bytes(self, text):
        self.calls["token_bytes"] += 1
        return [1] * len(text)


def documents(n, source, domain, offset, split="train"):
    out = []
    for i in range(n):
        text = "".join(ALPHABET[(i * 7 + j * 3 + offset) % len(ALPHABET)] for j in range(60 + 11 * i))
        out.append(
            {
                "document_id": f"{source}-{i}", "source_id": source, "domain": domain, "canonical_url": f"u{source}{i}",
                "curated_sha256": f"{i:064x}", "family_id": f"f{source}", "split": split, "text": text,
            }
        )  # fmt: skip
    return out


@pytest.fixture
def corpus():
    return documents(5, "s1", "alpha", 0) + documents(5, "s2", "beta", 5)


def test_cached_tokenizer_returns_identical_results_and_computes_each_input_once(corpus):
    raw = FakeTokenizer()
    cached = fast.CachedTokenizer(raw)
    first = [list(pack(corpus, cached, 16, 3, epoch)) for epoch in range(3)]
    plain = [list(pack(corpus, FakeTokenizer(), 16, 3, epoch)) for epoch in range(3)]
    assert [fast.packing_digest(x) for x in first] == [fast.packing_digest(x) for x in plain]
    assert raw.calls["encode"] == len(corpus) and raw.calls["token_bytes"] == len(corpus)
    assert raw.calls["decode"] == len(corpus)


def test_row_targets_partition_supervised_positions_and_bytes_by_domain(corpus):
    tok, domains = fast.CachedTokenizer(FakeTokenizer()), fast.domain_map(corpus)
    assert domains == {"s1": "alpha", "s2": "beta"}
    by_id = {d["document_id"]: d for d in corpus}
    total = Counter()
    for p in pack(corpus, tok, 16, 7, 0):
        positions, nbytes = fast.row_targets(p, tok, by_id, domains)
        assert len(positions) == len(p.ids) - 1
        assert sum(x is not None for x in positions) == p.supervised_tokens
        assert sum(nbytes.values()) == p.target_bytes
        total.update(x for x in positions if x is not None)
    expected = {
        "alpha": sum(len(d["text"]) - 1 for d in corpus[:5]),
        "beta": sum(len(d["text"]) - 1 for d in corpus[5:]),
    }
    assert dict(total) == expected


def test_domain_map_rejects_a_source_with_two_domains():
    docs = documents(1, "s", "a", 0) + [{**documents(1, "s", "b", 1)[0], "document_id": "x"}]
    with pytest.raises(ValueError):
        fast.domain_map(docs)


def test_simulate_updates_matches_a_manual_epoch_loop_and_separates_unique_from_repeated(corpus):
    tok, domains = fast.CachedTokenizer(FakeTokenizer()), fast.domain_map(corpus)
    acc = fast.simulate_updates(corpus, tok, 16, 5, 4, 37, domains)
    unique = sum(len(d["text"]) - 1 for d in corpus)
    assert acc["unique_supervised_positions_per_epoch"] == unique
    manual_steps = manual_sup = epoch = 0
    while manual_steps < 37:
        packed = list(pack(corpus, tok, 16, 5, epoch))
        for cursor in range(0, len(packed), 4):
            if manual_steps == 37:
                break
            n = sum(p.supervised_tokens for p in packed[cursor : cursor + 4])
            if n:
                manual_steps += 1
                manual_sup += n
        epoch += 1
    assert acc["updates"] == 37 and acc["supervised_target_exposures"] == manual_sup
    assert acc["unique_supervised_exposures"] + acc["repeated_supervised_exposures"] == manual_sup
    assert acc["unique_supervised_exposures"] == min(manual_sup, unique)
    assert sum(acc["supervised_by_domain"].values()) == manual_sup
    assert len(acc["epochs"]) == epoch and acc["epochs"][0]["complete"]


def test_probe_documents_are_stratified_deterministic_and_seed_dependent(corpus):
    chosen = fast.probe_documents(corpus, 20261202)
    assert chosen == fast.probe_documents(list(reversed(corpus)), 20261202)
    assert Counter(d["domain"] for d in chosen) == {"alpha": 4, "beta": 4}
    assert {d["document_id"] for d in chosen} != {d["document_id"] for d in fast.probe_documents(corpus, 1)}


def test_verified_rows_never_loads_the_test_split():
    for split in ("test", "all", ""):
        with pytest.raises(ValueError):
            fast.verified_rows("unused", split)
