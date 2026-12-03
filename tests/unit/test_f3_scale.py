"""F3 pipeline unit tests. Strings here are TEST-ONLY fixtures; none enters a corpus."""

import json

import pytest

from rina.data.acquisition.store import RawStore
from rina.data.scale import pmc, pydocs, sebooks
from rina.data.scale.common import CachedFetcher, CandidateLog, pii_problems, rank, rights_problems, write_text
from rina.data.scale.neardup import LSHConfig, measure_recall, perturb, scalable_pairs
from rina.data.scale.process import process
from rina.data.scale.review import checklist_for, gate_status, import_decisions, packet_id, select_sample

WORDS = (
    "the river carried small boats past quiet houses while people argued about weather prices and old stories".split()
)


def prose(seed: int, n: int = 400) -> str:
    out, x = [], seed
    for _ in range(n):
        x = (x * 1103515245 + 12345) % 2**31
        out.append(WORDS[x % len(WORDS)] + ("." if x % 11 == 0 else ""))
    return " ".join(out) + "\n"


JATS = b"""<?xml version="1.0"?><!DOCTYPE article PUBLIC "-//NLM//DTD JATS//EN" "x.dtd">
<article xml:lang="en" article-type="research-article" xmlns:xlink="http://www.w3.org/1999/xlink">
<front><journal-meta><journal-title-group><journal-title>J Test</journal-title></journal-title-group></journal-meta>
<article-meta><title-group><article-title>A Title</article-title></title-group>
<contrib-group><contrib contrib-type="author"><name><surname>Doe</surname><given-names>Jane</given-names></name>
<email>jane@example.org</email></contrib></contrib-group>
<pub-date pub-type="epub"><year>2020</year></pub-date>
<permissions><license xlink:href="https://creativecommons.org/licenses/by/4.0/">
<license-p>CC BY</license-p></license></permissions>
<abstract><p>Short abstract.</p></abstract></article-meta></front>
<body><sec><title>Methods</title><p>We measured <xref ref-type="bibr" rid="b1">1</xref> things
(<xref ref-type="bibr" rid="b2">2</xref>).</p>
<table-wrap><p>skip me</p></table-wrap></sec></body></article>"""


def test_pmc_prefetch_and_jats():
    ok = {"is_pmc_openaccess": True, "license_code": "CC BY", "citation": "J. 2019 Jan;1:1"}
    assert pmc.prefetch_problems(ok) == []
    assert pmc.prefetch_problems({**ok, "license_code": "CC BY-NC"})
    assert pmc.prefetch_problems({**ok, "citation": "J. 2024 Jan"})
    assert "retracted" in pmc.prefetch_problems({**ok, "is_retracted": True})
    art = pmc.parse_jats(JATS)
    assert art["authors"] == ["Jane Doe"] and art["pub_years"] == [2020]
    assert pmc.spdx_from_license(art["licenses"]) == "CC-BY-4.0"
    assert "skip me" not in art["text"] and "jane@example.org" not in art["text"]
    assert "We measured things" in art["text"]
    with pytest.raises(ValueError):
        pmc.strip_doctype(b"<!DOCTYPE a [<!ENTITY x 'y'>]><a/>")
    starts = pmc.window_starts(5)
    assert starts == pmc.window_starts(5) and all(1_000_000 <= int(s[3:]) < 13_000_000 for s in starts)


def test_pydocs_toctree_and_rst():
    src = "Title\n=====\n\n.. toctree::\n   :maxdepth: 2\n\n   intro\n   sub/page.rst\n   Custom <other>\n\nafter\n"
    assert pydocs.toctree_children("Doc/tutorial/index.rst", src) == [
        "Doc/tutorial/intro.rst", "Doc/tutorial/sub/page.rst", "Doc/tutorial/other.rst",
    ]  # fmt: skip
    text, authors = pydocs.rst_to_text(
        ".. module:: m\n.. sectionauthor:: A B <a@b.c>\n\nUse :func:`os.path.join` and ``x`` and **bold**.\n"
    )
    assert "os.path.join" in text and "``" not in text and "**" not in text and ".. module" not in text
    assert authors == ["A B <a@b.c>"]


def test_se_helpers():
    sm = b"<urlset><url><loc>https://standardebooks.org/ebooks/a-b/c-d</loc></url><url><loc>https://standardebooks.org/blog</loc></url></urlset>"
    assert sebooks.slugs_from_sitemap(sm) == ["a-b_c-d"]
    assert sebooks.colophon_year(b"<p>Title\n was published in 1813 by <b>X</b></p>") == 1813
    xh = b'<html xmlns="http://www.w3.org/1999/xhtml"><body><h2>I</h2><p>It is <i>true</i>.<br/>Next</p></body></html>'
    assert sebooks.xhtml_text(xh) == "I\n\nIt is true.\nNext"
    with pytest.raises(ValueError):
        sebooks.xhtml_text(b"<!DOCTYPE x><html/>")


def test_pii_and_rights_markers():
    assert pii_problems("write a@b.org or call 555-123-4567")
    assert pii_problems("plain text") == []
    assert rights_problems("Reprinted with permission from the publisher")
    assert rights_problems("It was a quiet day.") == []


def test_cached_fetcher_is_resumable(tmp_path):
    store = RawStore(tmp_path)
    calls = []

    class FakeAcq:
        def acquire(self, url):
            calls.append(url)
            return store.archive(
                source_id="s",
                url=url,
                final_url=url,
                data=b"hello " + url.encode(),
                content_type="text/plain",
                retrieved_at="t",
            )

    class Src:
        source_id = "s"

    f = CachedFetcher(store, Src(), FakeAcq())
    f.get("https://x/a")
    f.get("https://x/a")
    assert calls == ["https://x/a"]
    f2 = CachedFetcher(store, Src(), FakeAcq())  # a restarted run reads the archive instead of the network
    data, _ = f2.get("https://x/a")
    assert data == b"hello https://x/a" and calls == ["https://x/a"]


def test_candidate_log_resumes(tmp_path):
    log = CandidateLog(tmp_path / "c.jsonl")
    log.append({"unit_id": "u1", "stage": "acquired"})
    assert CandidateLog(tmp_path / "c.jsonl").done == {"u1"}


def test_scalable_near_dup_matches_exact_reference():
    base = {f"d{i}": prose(i + 1, 600) for i in range(6)}
    rep = measure_recall(base, n_variant_bases=3, rates=(0.02, 0.1), configs=(LSHConfig(bands=32),))
    for t in ("0.5", "0.6", "0.7", "0.8", "0.9"):
        row = rep["by_threshold"][t]["bands32x4"]
        assert row["false_pairs"] == 0  # verification is exact: LSH only affects recall
        if float(t) >= 0.7:  # 32 bands x 4 rows: P(candidate | J>=0.7) > 0.999
            assert row["recall"] >= 0.99 or rep["by_threshold"][t]["exact_pairs"] == 0
    assert perturb("a b c d e f", 0.0, 1) == "a b c d e f"
    from rina.data.deduplication.dedup import shingles

    pairs, _ = scalable_pairs({"a": shingles(prose(1)), "b": shingles(prose(1)), "c": shingles(prose(9))}, 0.8)
    assert pairs == {("a", "b")}


def _mk(tmp_path, unit, text, source="s1", family=None):
    sha = write_text(tmp_path / source / "extracted", text)
    return {
        "unit_id": unit, "source_id": source, "domain": "legal", "title": unit, "canonical_url": f"https://x/{unit}",
        "family_key": family or unit, "publication_date": "2020", "author": "A", "revision": "r", "license_id": "L",
        "language": "en", "acquisition_method": "m", "attribution": "att", "rights_evidence": ["r"], "authorship_evidence": ["a"],
        "problems": [], "raw": {f"https://x/{unit}": "0" * 64}, "raw_bytes": len(text), "text_sha256": sha, "text_chars": len(text),
        "retrieval_date": "t", "extraction_version": "v", "stage": "acquired", "notes": {},
    }  # fmt: skip


def test_process_dedup_families_splits(tmp_path):
    texts = {f"u{i}": prose(100 + i, 500) for i in range(8)}
    rows = [_mk(tmp_path, u, t) for u, t in texts.items()]
    rows.append(_mk(tmp_path, "dupnear", perturb(texts["u0"], 0.02, 3)))
    rows.append(_mk(tmp_path, "dupexact", texts["u1"]))
    log = CandidateLog(tmp_path / "s1" / "candidates.jsonl")
    for r in rows:
        log.append(r)
    out, stats = process(tmp_path)
    by = {c["unit_id"]: c for c in out}
    assert (
        "exact_duplicate" in by["dupexact"]["rejection_reasons"] or "exact_duplicate" in by["u1"]["rejection_reasons"]
    )
    assert any("near_duplicate" in w for w in by["dupnear"]["rejection_reasons"] + by["u0"]["rejection_reasons"])
    assert by["dupnear"]["family_id"] == by["u0"]["family_id"]
    splits = {c["provisional_split"] for c in out if c["review_eligible"]}
    assert "train" in splits
    assert stats["benchmark_contamination"].startswith("not_run")


def test_review_sampling_and_import(tmp_path):
    cands = [
        {
            **_mk(tmp_path, f"u{i}", prose(i, 500)),
            "review_eligible": True,
            "rejection_reasons": [],
            "quality_flags": [],
            "words": 1,
        }
        for i in range(12)
    ]
    s1 = select_sample(cands, "s1", total=5)
    assert s1 == select_sample(cands, "s1", total=5) and len(s1) == 5
    ids = [f"s1--{c['unit_id']}" for c in s1]
    cl = checklist_for("s1")
    path = tmp_path / "dec.jsonl"
    ok = {k: True for k in cl}
    export = {
        "packet": packet_id(ids),
        "reviewer": "H",
        "decisions": [{"document_id": i, "decision": "approve", "checklist": ok} for i in ids],
    }
    assert import_decisions({**export, "reviewer": "other"}, ids, "H", cl, path)  # reviewer must match
    bad = {**export, "decisions": [{"document_id": ids[0], "decision": "approve", "checklist": {}}]}
    assert import_decisions(bad, ids, "H", cl, path) and not path.exists()
    assert import_decisions(export, ids, "H", cl, path) == []
    g = gate_status(ids, path)
    assert g["passed"] and g["approved"] == 5
    rej = {
        **export,
        "decisions": [{"document_id": ids[0], "decision": "reject", "reject_class": "rights", "note": "n"}],
    }
    assert import_decisions(rej, ids, "H", cl, tmp_path / "d2.jsonl") == []
    assert not gate_status(ids, tmp_path / "d2.jsonl")["passed"]
    assert rank(1, "a") == rank(1, "a") and json.dumps({})


def test_trigram_baseline_properties():
    from rina.training.f3_baselines import Trigram, supervised_triples

    docs = [[1, 2, 3, 4, 1, 2, 3, 5], [1, 2, 3, 4]]
    m = Trigram(docs, vocab=16)
    for a, b in ((1, 2), (2, 3), (9, 9)):  # a proper distribution for seen and unseen contexts
        assert abs(sum(m.p_trigram(a, b, w, 0.5) for w in range(16)) - 1.0) < 1e-9
    assert m.p_trigram(1, 2, 3, 0.5) > m.p_trigram(1, 2, 7, 0.5)
    assert m.p_trigram(None, 2, 3, 0.5) == m.p_bigram(2, 3, 0.5)  # first target of a fragment: bigram fallback

    class P:  # a packed row: one fragment of 4 tokens followed by padding
        ids = [5, 6, 7, 8, 0, 0]
        valid = [True] * 4 + [False] * 2
        reset = [True, False, False, False, False, False]
        provenance = [{"start": 0, "end": 4, "source_id": "s"}]

    assert supervised_triples([P]) == [(None, 5, 6, "s"), (5, 6, 7, "s"), (6, 7, 8, "s")]
