"""Content-addressed manifests and the F3-B evidence directory guard (test-only files)."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_manifest_is_content_addressed_immutable_and_verifiable(tmp_path):
    m = load("f3b_manifest")
    (tmp_path / "a.txt").write_text("alpha")
    first = m.build("pool", [tmp_path / "a.txt"], tmp_path / "out", {"k": 1}, root=tmp_path)
    assert first == m.build(
        "pool", [tmp_path / "a.txt"], tmp_path / "out", {"k": 1}, root=tmp_path
    )  # same content, same path, nothing rewritten
    assert m.verify(first, tmp_path) == []
    second = m.build("pool", [tmp_path / "a.txt"], tmp_path / "out", {"k": 2}, supersedes=first.name, root=tmp_path)
    assert second != first and first.exists()  # a new state never overwrites the old one
    (tmp_path / "a.txt").write_text("changed")
    assert any("changed" in p for p in m.verify(first, tmp_path))
    (tmp_path / "a.txt").write_text("alpha")
    first.write_text(first.read_text().replace('"k": 1', '"k": 9'))
    assert "manifest content hash mismatch" in m.verify(first, tmp_path)
    with pytest.raises(FileExistsError):
        m.build(
            "pool", [tmp_path / "a.txt"], tmp_path / "out", {"k": 1}, root=tmp_path
        )  # same name+hash path now holds tampered content


def test_f3b_evidence_dir_never_reuses_or_enters_the_pinned_f3a_evidence(tmp_path):
    mod = load("f3b_process")
    out = mod.output_dir("v1", tmp_path)
    out.mkdir()
    with pytest.raises(FileExistsError):
        mod.output_dir("v1", tmp_path)
    with pytest.raises(ValueError):
        mod.output_dir("../x", tmp_path)


def _words(tag, n=400):
    return " ".join(f"{tag}{i % 97}x{i}" for i in range(n))  # test-only strings, never a corpus


def test_fixed_reference_excludes_duplicates_leaks_and_heldout_families(tmp_path):
    import hashlib

    mod = load("f3b_process")
    base_val, base_tr = _words("val"), _words("trn")
    hist = [
        {
            "document_id": "h:val",
            "split": "validation",
            "family_id": "fam-val",
            "text": base_val,
            "extracted_sha256": "a",
        },
        {"document_id": "h:trn", "split": "train", "family_id": "fam-trn", "text": base_tr, "extracted_sha256": "b"},
    ]
    new = {
        "dup": base_val,  # exact duplicate of a historical validation document
        "leak": base_val[: len(base_val) // 2]
        + " "
        + _words("zzz", 200),  # new train sharing specific 13-grams with historical validation
        "fam": _words("fam"),  # clean text but linked to a historical held-out family
        "ok": _words("fresh"),
    }
    rows = []
    for k, t in new.items():
        rows.append(
            {
                "source_id": "n", "unit_id": k, "stage": "acquired", "review_eligible": True, "provisional_split": "train",
                "text_sha256": hashlib.sha256(t.encode()).hexdigest(), "rejection_reasons": [],
                "family_key": "fam-val" if k == "fam" else f"n:{k}", "family_id": f"n:{k}",
            }
        )  # fmt: skip
    texts = {f"n:{k}": t for k, t in new.items()}
    st = mod.apply_fixed_reference(rows, texts, hist, tmp_path)
    ok = {c["unit_id"]: c["review_eligible"] for c in rows}
    assert ok == {"dup": False, "leak": False, "fam": False, "ok": True}
    assert st["new_eligible_after"] == 1 and st["historical_splits"] == {"validation": 1, "train": 1}
    assert not (tmp_path / "ref-leak.sqlite").exists()
