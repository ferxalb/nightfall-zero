"""Apply the exact frozen v1 vocabulary to a verified later corpus snapshot."""

import json
import os
import tempfile
from pathlib import Path

from rina.data.deduplication.dedup import normalized_key
from rina.data.learning.tokenizer import Tokenizer, digest
from rina.data.snapshots import load_snapshot
from rina.data.snapshots.snapshot import _canon, _sha

V1_SNAPSHOT = "1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb"
V1_SNAPSHOT_MANIFEST = "e1656371b50f900003987e73524a8435a822cc1448ce1ff9c558450cdc45aa78"
V1_MODEL = "29302e67cef72d13d06eb02f5089d1a4627ec34bd748c6c64d7a5ceb2917bfd9"
V1_TOKENIZER_MANIFESTS = frozenset(
    {
        "1773d0c57d236cc8ee1286923d647454b7060a2584b2ee90a1624ed0c4c030f6",  # runtime
        "7964212d1dd33d4acc1bc1c0adcf392a9ca2c8104a78e2d25eafa65a8d3750ef",  # audited copy
    }
)


def _verified_rows(snapshot: Path, manifest: dict) -> list[dict]:
    rows = sorted(load_snapshot(snapshot).to_pylist(), key=lambda row: row["document_id"])
    content = {
        "schema_version": manifest["schema_version"],
        "config": manifest["filtering_and_split_config"],
        "documents": [[r["document_id"], r["curated_sha256"], r["split"], r["family_id"]] for r in rows],
    }
    if _sha(_canon(content)) != snapshot.name:
        raise ValueError("snapshot content-address mismatch")
    if _sha(_canon([{k: v for k, v in r.items() if k != "text"} for r in rows])) != manifest["source_manifest_sha256"]:
        raise ValueError("snapshot provenance manifest mismatch")
    return rows


def _validate_splits(origin_rows: list[dict], target_rows: list[dict]) -> None:
    origin = {r["document_id"]: r for r in origin_rows}
    split_by_text, split_by_family = {}, {}
    for row in [*origin_rows, *target_rows]:
        document = row["document_id"]
        if document in origin and any(row[k] != origin[document][k] for k in ("curated_sha256", "split", "family_id")):
            raise ValueError(f"v1 document {document} changed content, split, or family")
        split = row["split"]
        if split_by_text.setdefault(normalized_key(row["text"]), split) != split:
            raise ValueError(f"normalized duplicate crosses splits at {document}")
        family = row["family_id"] or document
        if split_by_family.setdefault(family, split) != split:
            raise ValueError(f"document family crosses splits at {document}")


def bind_v1_tokenizer(tokenizer_dir: Path, origin: Path, target: Path, output: Path) -> dict:
    """Create a new tokenizer directory accepted by existing training and inference callers."""
    if origin.name != V1_SNAPSHOT or target.name == V1_SNAPSHOT:
        raise ValueError("binding requires the frozen v1 origin and a different target snapshot")
    if output.exists():
        raise FileExistsError(output)

    origin_bytes = (origin / "manifest.json").read_bytes()
    target_bytes = (target / "manifest.json").read_bytes()
    tokenizer_manifest = digest(tokenizer_dir / "manifest.json")
    model_bytes = (tokenizer_dir / "tokenizer.model").read_bytes()
    if _sha(origin_bytes) != V1_SNAPSHOT_MANIFEST or tokenizer_manifest not in V1_TOKENIZER_MANIFESTS:
        raise ValueError("binding requires the pinned v1 snapshot and tokenizer manifests")
    if _sha(model_bytes) != V1_MODEL:
        raise ValueError("binding requires the exact frozen v1 tokenizer model")

    tok = Tokenizer(tokenizer_dir, origin.name)
    origin_rows = _verified_rows(origin, json.loads(origin_bytes))
    target_meta = json.loads(target_bytes)
    target_rows = _verified_rows(target, target_meta)
    _validate_splits(origin_rows, target_rows)
    del origin_rows

    manifest = {
        "model_sha256": V1_MODEL,
        "sentencepiece": tok.manifest["sentencepiece"],
        "options": tok.manifest["options"],
        "snapshot": target.name,
        "snapshot_manifest_sha256": _sha(target_bytes),
        "vocabulary_binding": {
            "version": 1,
            "fit_snapshot": V1_SNAPSHOT,
            "fit_snapshot_manifest_sha256": V1_SNAPSHOT_MANIFEST,
            "fit_tokenizer_manifest_sha256": tokenizer_manifest,
            "target_parquet_sha256": target_meta["parquet_sha256"],
            "target_source_manifest_sha256": target_meta["source_manifest_sha256"],
        },
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tokenizer-binding-", dir=output.parent) as temporary:
        staged = Path(temporary) / "binding"
        staged.mkdir()
        (staged / "tokenizer.model").write_bytes(model_bytes)
        (staged / "manifest.json").write_bytes(manifest_bytes)
        Tokenizer(staged, target.name)
        os.rename(staged, output)

    return {"snapshot": target.name, "tokenizer_manifest_sha256": _sha(manifest_bytes), "model_sha256": V1_MODEL}
