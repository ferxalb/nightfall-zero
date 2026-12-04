import json

import pytest

from rina.data.learning import tokenizer_binding
from rina.data.learning.tokenizer import digest
from rina.data.provenance import Split
from rina.data.snapshots import SnapshotConfig, freeze_snapshot
from tests.conftest import LICENSES


@pytest.fixture
def inputs(make_record, monkeypatch, tmp_path):
    origin_record, text = make_record("original", "Frozen evaluation record", split=Split.TEST)
    origin = freeze_snapshot([origin_record], {"original": text}, tmp_path, SnapshotConfig(allowed_licenses=LICENSES))
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.model").write_bytes(b"fixed vocabulary bytes for test")
    (tokenizer / "manifest.json").write_text('{"options":{},"sentencepiece":"0.2.1"}')

    class TestTokenizer:
        def __init__(self, directory, snapshot):
            self.manifest = json.loads((directory / "manifest.json").read_text())

    monkeypatch.setattr(tokenizer_binding, "Tokenizer", TestTokenizer)
    monkeypatch.setattr(tokenizer_binding, "V1_SNAPSHOT", origin.name)
    monkeypatch.setattr(tokenizer_binding, "V1_SNAPSHOT_MANIFEST", digest(origin / "manifest.json"))
    monkeypatch.setattr(tokenizer_binding, "V1_TOKENIZER_MANIFESTS", {digest(tokenizer / "manifest.json")})
    monkeypatch.setattr(tokenizer_binding, "V1_MODEL", digest(tokenizer / "tokenizer.model"))
    return origin_record, text, origin, tokenizer


def test_binding_preserves_model_and_records_fitting_lineage(inputs, make_record, tmp_path):
    record, text, origin, tokenizer = inputs
    added, added_text = make_record("additional", "Newly admitted document", split=Split.TRAIN)
    target = freeze_snapshot(
        [record, added],
        {"original": text, "additional": added_text},
        tmp_path,
        SnapshotConfig(allowed_licenses=LICENSES),
    )
    output = tmp_path / "bound"
    result = tokenizer_binding.bind_v1_tokenizer(tokenizer, origin, target, output)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["snapshot"] == target.name
    assert manifest["snapshot_manifest_sha256"] == digest(target / "manifest.json")
    assert manifest["vocabulary_binding"]["fit_snapshot"] == origin.name
    assert manifest["vocabulary_binding"]["fit_tokenizer_manifest_sha256"] == digest(tokenizer / "manifest.json")
    assert result["model_sha256"] == digest(output / "tokenizer.model") == digest(tokenizer / "tokenizer.model")
    assert result["tokenizer_manifest_sha256"] == digest(output / "manifest.json")
    assert result == tokenizer_binding.bind_v1_tokenizer(tokenizer, origin, target, tmp_path / "replica")
    with pytest.raises(FileExistsError):
        tokenizer_binding.bind_v1_tokenizer(tokenizer, origin, target, output)


def test_binding_rejects_moving_a_v1_held_out_document_into_training(inputs, tmp_path):
    record, text, origin, tokenizer = inputs
    moved = record.model_copy(update={"split": Split.TRAIN})
    target = freeze_snapshot([moved], {"original": text}, tmp_path, SnapshotConfig(allowed_licenses=LICENSES))
    output = tmp_path / "bound"
    with pytest.raises(ValueError, match="changed content, split, or family"):
        tokenizer_binding.bind_v1_tokenizer(tokenizer, origin, target, output)
    assert not output.exists()


def test_binding_rejects_normalized_duplicate_across_origin_and_target(inputs, make_record, tmp_path):
    _, _, origin, tokenizer = inputs
    added, text = make_record("renamed", "FROZEN   EVALUATION RECORD", split=Split.TRAIN)
    target = freeze_snapshot([added], {"renamed": text}, tmp_path, SnapshotConfig(allowed_licenses=LICENSES))
    with pytest.raises(ValueError, match="normalized duplicate crosses splits"):
        tokenizer_binding.bind_v1_tokenizer(tokenizer, origin, target, tmp_path / "bound")
