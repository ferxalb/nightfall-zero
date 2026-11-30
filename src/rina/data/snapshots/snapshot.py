"""Immutable, content-addressed corpus snapshots (Parquet + manifest).

``freeze_snapshot`` is fail-closed: a single non-admissible record, hash mismatch,
duplicate document, or family split-leak aborts the whole freeze. Snapshot
identity depends only on content and configuration (not on time or git state),
so identical inputs reproduce the same ``snapshot_id``. ``load_snapshot`` is the
only sanctioned read path for training: it verifies integrity first.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from rina.data.deduplication.dedup import MinHashConfig, split_leakage
from rina.data.provenance.schema import (
    DEFAULT_DOMAINS,
    SCHEMA_VERSION,
    DocumentRecord,
    admission_violations,
)

MANIFEST_NAME = "manifest.json"
PARQUET_NAME = "corpus.parquet"


class SnapshotError(RuntimeError):
    pass


class EmptyCorpusError(SnapshotError):
    """No approved documents: there is nothing to freeze (approved corpus size is 0)."""


@dataclass(frozen=True)
class SnapshotConfig:
    allowed_licenses: frozenset[str]
    allowed_domains: frozenset[str] = DEFAULT_DOMAINS
    allowed_languages: frozenset[str] = frozenset({"en"})
    split_ratios: tuple[float, float, float] = (0.9, 0.05, 0.05)
    dedup: MinHashConfig = field(default_factory=MinHashConfig)
    near_dup_threshold: float = 0.8

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["allowed_licenses"] = sorted(self.allowed_licenses)
        d["allowed_domains"] = sorted(self.allowed_domains)
        d["allowed_languages"] = sorted(self.allowed_languages)
        return d


def _canon(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _record_row(rec: DocumentRecord, text: str) -> dict[str, Any]:
    row = json.loads(rec.model_dump_json())
    row["text"] = text
    return row


def _table(records: list[DocumentRecord], texts: Mapping[str, str]) -> pa.Table:
    rows = [_record_row(r, texts[r.document_id]) for r in sorted(records, key=lambda r: r.document_id)]
    return pa.Table.from_pylist(rows)


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=True)  # noqa: S607
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _validate(records: list[DocumentRecord], texts: Mapping[str, str], cfg: SnapshotConfig) -> None:
    if not records:
        raise EmptyCorpusError("no approved documents; refusing to freeze an empty corpus")
    errors: list[str] = []
    ids = [r.document_id for r in records]
    if len(ids) != len(set(ids)):
        errors.append("duplicate document_id")
    curated = [r.curated_sha256 for r in records]
    if len(curated) != len(set(curated)):
        errors.append("duplicate curated content")
    for r in records:
        for v in admission_violations(
            r,
            allowed_licenses=cfg.allowed_licenses,
            allowed_domains=cfg.allowed_domains,
            allowed_languages=cfg.allowed_languages,
        ):
            errors.append(f"{r.document_id}: {v}")
        text = texts.get(r.document_id)
        if text is None:
            errors.append(f"{r.document_id}: missing curated text")
        elif _sha(text.encode("utf-8")) != r.curated_sha256:
            errors.append(f"{r.document_id}: curated_sha256 does not match text")
    leaks = split_leakage(
        {r.document_id: r.family_id or r.document_id for r in records},
        {r.document_id: r.split.value for r in records},
    )
    errors.extend(f"family {f} spans splits {sorted(s)}" for f, s in leaks.items())
    if errors:
        raise SnapshotError("snapshot rejected:\n  " + "\n  ".join(errors))


def _stats(records: list[DocumentRecord], texts: Mapping[str, str]) -> dict[str, Any]:
    def by(attr: str) -> dict[str, int]:
        vals = [getattr(r, attr) for r in records]
        return dict(sorted(Counter(v if isinstance(v, str) else v.value for v in vals).items()))

    return {
        "documents": len(records),
        "bytes": sum(len(texts[r.document_id].encode("utf-8")) for r in records),
        "by_split": by("split"),
        "by_domain": by("domain"),
        "by_language": by("language"),
        "bytes_by_split": {
            s: sum(len(texts[r.document_id].encode("utf-8")) for r in records if r.split.value == s)
            for s in sorted({r.split.value for r in records})
        },
    }


def freeze_snapshot(
    records: list[DocumentRecord], texts: Mapping[str, str], out_root: Path, cfg: SnapshotConfig
) -> Path:
    _validate(records, texts, cfg)
    table = _table(records, texts)
    snapshot_id = _sha(
        _canon(
            {
                "schema_version": SCHEMA_VERSION,
                "config": cfg.to_json(),
                "documents": [
                    [r.document_id, r.curated_sha256, r.split.value, r.family_id]
                    for r in sorted(records, key=lambda r: r.document_id)
                ],
            }
        )
    )
    out_root = Path(out_root)
    final = out_root / snapshot_id
    if final.exists():
        raise SnapshotError(f"snapshot {snapshot_id} already exists; snapshots are immutable")
    out_root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=out_root, prefix=".tmp-"))
    try:
        pq.write_table(table, tmp / PARQUET_NAME, compression="zstd", use_dictionary=False, write_statistics=False)
        ordered = sorted(records, key=lambda r: r.document_id)
        manifest = {
            "corpus_version": snapshot_id,
            "schema_version": SCHEMA_VERSION,
            "parquet_sha256": _sha((tmp / PARQUET_NAME).read_bytes()),
            "source_manifest_sha256": _sha(_canon([json.loads(r.model_dump_json()) for r in ordered])),
            "documents": [{"document_id": r.document_id, "curated_sha256": r.curated_sha256} for r in ordered],
            "extraction_versions": sorted({r.extraction_version for r in records if r.extraction_version}),
            "filtering_and_split_config": cfg.to_json(),
            "statistics": _stats(records, texts),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": _git_commit(),
        }
        (tmp / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        for p in tmp.iterdir():
            os.chmod(p, 0o444)
        os.rename(tmp, final)  # atomic; fails if final appeared concurrently on most filesystems
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    os.chmod(final, 0o555)  # noqa: S103 - read-only directory is intentional
    return final


def verify_snapshot(snapshot_dir: Path) -> list[str]:
    """Recompute every integrity check; return problems (empty list = verified)."""
    d = Path(snapshot_dir)
    try:
        manifest = json.loads((d / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"unreadable manifest: {exc}"]
    problems: list[str] = []
    if manifest.get("corpus_version") != d.name:
        problems.append("directory name != corpus_version")
    try:
        data = (d / PARQUET_NAME).read_bytes()
    except OSError as exc:
        return [*problems, f"unreadable parquet: {exc}"]
    if _sha(data) != manifest["parquet_sha256"]:
        problems.append("parquet sha256 mismatch")
        return problems
    rows = pq.read_table(d / PARQUET_NAME).to_pylist()
    expected = {x["document_id"]: x["curated_sha256"] for x in manifest["documents"]}
    if {r["document_id"] for r in rows} != set(expected):
        problems.append("document set differs from manifest")
    c = manifest["filtering_and_split_config"]
    cfg = SnapshotConfig(
        allowed_licenses=frozenset(c["allowed_licenses"]),
        allowed_domains=frozenset(c["allowed_domains"]),
        allowed_languages=frozenset(c["allowed_languages"]),
    )
    records, texts = [], {}
    for row in rows:
        text = row.pop("text")
        rec = DocumentRecord.model_validate(row)
        records.append(rec)
        texts[rec.document_id] = text
        if _sha(text.encode("utf-8")) != expected.get(rec.document_id):
            problems.append(f"{rec.document_id}: text hash mismatch")
    try:
        _validate(records, texts, cfg)
    except SnapshotError as exc:
        problems.append(str(exc))
    return problems


def load_snapshot(snapshot_dir: Path) -> pa.Table:
    """The only sanctioned read path for training: verify, then load."""
    problems = verify_snapshot(snapshot_dir)
    if problems:
        raise SnapshotError("snapshot failed verification: " + "; ".join(problems))
    return pq.read_table(Path(snapshot_dir) / PARQUET_NAME)
