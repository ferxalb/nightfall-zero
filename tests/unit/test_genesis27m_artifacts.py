import json

import pytest

from rina.training.artifacts import communication_integrity, file_sha256, write_json_atomic


def test_communication_integrity_binds_each_checkpoint_and_manifest(tmp_path):
    binding = {
        "parent_checkpoint_sha256": "a" * 64,
        "snapshot_id": "b" * 64,
        "snapshot_manifest_sha256": "c" * 64,
        "tokenizer_sha256": "d" * 64,
        "source_manifest_sha256": "e" * 64,
    }
    checkpoint = tmp_path / "B-dialogue-step-00000000.pt"
    checkpoint.write_bytes(b"checkpoint bytes")
    manifest_path = checkpoint.with_name(f"{checkpoint.name}.manifest.json")
    manifest_path.write_text(
        json.dumps(
            {
                "stage": "B-dialogue",
                "checkpoint": checkpoint.name,
                "checkpoint_sha256": file_sha256(checkpoint),
                "binding": binding,
            }
        )
    )

    integrity = communication_integrity(tmp_path, stage="B-dialogue", binding=binding)

    assert integrity["schema"] == "rina-genesis27m-checkpoint-integrity-v1"
    assert integrity["files"][checkpoint.name] == {
        "sha256": file_sha256(checkpoint),
        "bytes": len(b"checkpoint bytes"),
    }
    assert integrity["checkpoint_manifests"][manifest_path.name]["sha256"] == file_sha256(manifest_path)

    checkpoint.write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="manifest does not match"):
        communication_integrity(tmp_path, stage="B-dialogue", binding=binding)


def test_communication_integrity_rejects_unmatched_and_empty_stages(tmp_path):
    binding = {"snapshot_id": "a" * 64}
    with pytest.raises(ValueError, match="no checkpoints"):
        communication_integrity(tmp_path, stage="C-instruction", binding=binding)

    (tmp_path / "C-instruction-step-00000000.pt").write_bytes(b"checkpoint")
    with pytest.raises(FileNotFoundError, match="checkpoint manifests are missing"):
        communication_integrity(tmp_path, stage="C-instruction", binding=binding)


def test_communication_integrity_rejects_orphan_manifest_and_json_write_is_append_only(tmp_path):
    checkpoint = tmp_path / "B-dialogue-step-00000000.pt"
    checkpoint.write_bytes(b"checkpoint")
    checkpoint.with_name(f"{checkpoint.name}.manifest.json").write_text("{}")
    (tmp_path / "orphan.pt.manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="one-to-one set"):
        communication_integrity(tmp_path, stage="B-dialogue", binding={})

    output = tmp_path / "metadata.json"
    write_json_atomic(output, {"ok": True})
    assert json.loads(output.read_text()) == {"ok": True}
    with pytest.raises(FileExistsError, match="append-only"):
        write_json_atomic(output, {"ok": False})
