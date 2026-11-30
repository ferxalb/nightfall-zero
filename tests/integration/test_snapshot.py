import hashlib
import os
import stat

import pyarrow.parquet as pq
import pytest

from rina.data.provenance import Split
from rina.data.snapshots import (
    EmptyCorpusError,
    SnapshotConfig,
    SnapshotError,
    freeze_snapshot,
    load_snapshot,
    verify_snapshot,
)
from tests.conftest import LICENSES

CFG = SnapshotConfig(allowed_licenses=LICENSES)


def build(make_record, n=3):
    recs, texts = [], {}
    for i in range(n):
        r, t = make_record(f"d{i}", f"test only document number {i}\n", split=Split.TRAIN if i else Split.VALIDATION)
        recs.append(r)
        texts[r.document_id] = t
    return recs, texts


def test_empty_corpus_refused(tmp_path):
    with pytest.raises(EmptyCorpusError):
        freeze_snapshot([], {}, tmp_path, CFG)


def test_freeze_verify_load_and_immutability(make_record, tmp_path):
    recs, texts = build(make_record)
    d = freeze_snapshot(recs, texts, tmp_path, CFG)
    assert verify_snapshot(d) == []
    table = load_snapshot(d)
    assert table.num_rows == 3 and "text" in table.column_names
    assert {"raw_sha256", "license_id", "authorship_evidence", "reviewer", "split"} <= set(table.column_names)
    assert stat.S_IMODE((d / "corpus.parquet").stat().st_mode) == 0o444
    with pytest.raises(SnapshotError, match="immutable"):
        freeze_snapshot(recs, texts, tmp_path, CFG)


def test_reproducible_id_and_bytes(make_record, tmp_path):
    recs, texts = build(make_record)
    a = freeze_snapshot(recs, texts, tmp_path / "a", CFG)
    b = freeze_snapshot(list(reversed(recs)), texts, tmp_path / "b", CFG)
    assert a.name == b.name
    assert (a / "corpus.parquet").read_bytes() == (b / "corpus.parquet").read_bytes()


def test_tamper_detected(make_record, tmp_path):
    recs, texts = build(make_record)
    d = freeze_snapshot(recs, texts, tmp_path, CFG)
    os.chmod(d, 0o755)
    os.chmod(d / "corpus.parquet", 0o644)
    with open(d / "corpus.parquet", "ab") as fh:
        fh.write(b"x")
    assert verify_snapshot(d)
    with pytest.raises(SnapshotError):
        load_snapshot(d)


def test_inadmissible_record_aborts_whole_freeze(make_record, tmp_path):
    recs, texts = build(make_record)
    bad, bt = make_record("bad", "other test text\n", license_id="unknown")
    with pytest.raises(SnapshotError, match="license_not_allowed"):
        freeze_snapshot([*recs, bad], {**texts, "bad": bt}, tmp_path, CFG)
    assert list(tmp_path.glob("*")) == []  # nothing written


def test_text_hash_mismatch_rejected(make_record, tmp_path):
    recs, texts = build(make_record)
    texts["d1"] = "silently altered text\n"
    with pytest.raises(SnapshotError, match="does not match"):
        freeze_snapshot(recs, texts, tmp_path, CFG)


def test_family_leak_across_splits_rejected(make_record, tmp_path):
    r1, t1 = make_record("a", "text a\n", family_id="fam", split=Split.TRAIN)
    r2, t2 = make_record("b", "text b\n", family_id="fam", split=Split.TEST)
    with pytest.raises(SnapshotError, match="spans splits"):
        freeze_snapshot([r1, r2], {"a": t1, "b": t2}, tmp_path, CFG)


def test_duplicate_content_rejected(make_record, tmp_path):
    r1, t = make_record("a", "same text\n")
    r2, _ = make_record("b", "same text\n")
    with pytest.raises(SnapshotError, match="duplicate curated"):
        freeze_snapshot([r1, r2], {"a": t, "b": t}, tmp_path, CFG)


def test_parquet_preserves_provenance_values(make_record, tmp_path):
    recs, texts = build(make_record, 2)
    d = freeze_snapshot(recs, texts, tmp_path, CFG)
    rows = {r["document_id"]: r for r in pq.read_table(d / "corpus.parquet").to_pylist()}
    assert rows["d0"]["curated_sha256"] == hashlib.sha256(texts["d0"].encode()).hexdigest()
    assert rows["d0"]["rights_evidence"] == ["test rights note"]
