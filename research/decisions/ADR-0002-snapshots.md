# ADR-0002: Immutable content-addressed snapshots (Parquet)
Status: accepted (pending owner review).
- **Design:** `freeze_snapshot` validates every record (aborts on any violation, hash mismatch, duplicate, family split-leak, empty corpus), writes zstd Parquet sorted by `document_id` + `manifest.json`, id = SHA-256 of canonical (schema, config, doc ids/hashes/splits/families). Atomic temp-dir rename; never overwrites; files read-only. `load_snapshot` verifies before returning data.
- **Reproducibility:** same inputs ⇒ same id and byte-identical Parquet (tested) **on the same pyarrow version**; the Parquet footer embeds the writer version, so cross-version byte equality is not guaranteed — `parquet_sha256` and `pyarrow` version should be pinned in experiment records.
- **Manifest gaps vs. directive:** dedup/split config recorded via `SnapshotConfig`; per-document source-manifest hash is aggregate. Language/domain stats included.
- **Alternatives:** Arrow IPC, JSONL — rejected for size/typing; Parquet is the directive's default.
