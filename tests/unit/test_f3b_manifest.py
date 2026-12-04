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
