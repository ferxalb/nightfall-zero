"""Reproduce the direct, pinned audit of the current canonical HF corpus revision.

Training data and source text are read only from ``data/quarantine``. This
script emits metadata and token counts only; it never approves, freezes, or
exports the corpus.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

REPO = "ferxalb/nightfall-zero-corpus"
REVISION = "a62c2a146310a0f594cca173f90f5c62b51dc8cc"
TOKENIZER_SHA256 = "29302e67cef72d13d06eb02f5089d1a4627ec34bd748c6c64d7a5ceb2917bfd9"
TRAIN_SHA256 = "969e325cb71f560d798f36b27bdb5636cca9295789832f4c31f3939af5b34dc6"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root: Path) -> dict:
    import sentencepiece as spm

    train_path = root / "train.parquet"
    tokenizer_path = root / "tokenizer.model"
    metadata = root / "metadata"
    if sha(train_path) != TRAIN_SHA256 or sha(tokenizer_path) != TOKENIZER_SHA256:
        raise ValueError("pinned parquet or tokenizer digest mismatch")
    accepted = json.loads((metadata / "accepted/audit.json").read_text(encoding="utf-8"))
    published_release = json.loads((metadata / "release-manifest.json").read_text(encoding="utf-8"))
    frozen = json.loads((metadata / "snapshot-manifest.json").read_text(encoding="utf-8"))
    extension = json.loads((metadata / "releases/2026-12-04-training-74c4eff9/audit.json").read_text(encoding="utf-8"))
    tokenizer_manifest = json.loads(
        (metadata / "releases/2026-12-04-training-74c4eff9/tokenizer/manifest.json").read_text(encoding="utf-8")
    )
    rows = pq.read_table(train_path).to_pylist()
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    counts = collections.Counter()
    tokens_by_domain = collections.Counter()
    tokens_by_source = collections.Counter()
    content_hash_mismatches = []
    for row in rows:
        ids = processor.encode(row["text"], out_type=int)
        n = len(ids)
        counts["token_positions"] += n
        counts["next_token_targets"] += max(0, n - 1)
        tokens_by_domain[row["domain"]] += n
        tokens_by_source[row["source_id"]] += n
        if hashlib.sha256(row["text"].encode("utf-8")).hexdigest() != row["curated_sha256"]:
            content_hash_mismatches.append(row["document_id"])

    by_field = {}
    for field in ("approval_status", "dataset_status", "synthetic_status"):
        by_field[field] = dict(sorted(collections.Counter(str(r.get(field)) for r in rows).items()))
    missing = {
        field: sum(not row.get(field) for row in rows)
        for field in (
            "author",
            "license_id",
            "canonical_url",
            "revision",
            "rights_evidence",
            "authorship_evidence",
            "review_evidence",
            "raw_sha256",
            "extracted_sha256",
            "curated_sha256",
            "text",
        )
    }
    ignition = json.loads(Path("research/ignition-02/measured.json").read_text(encoding="utf-8"))
    approval_path = Path("research/first-intelligence/corpus/consolidated-approval.json")
    a1_approval = json.loads(approval_path.read_text(encoding="utf-8"))
    if (
        a1_approval.get("status") != "SIGNED"
        or not a1_approval.get("signer")
        or not a1_approval.get("signed_on")
        or not a1_approval.get("predicted_snapshot_id")
    ):
        raise ValueError("the local A1 corpus admission does not contain a completed owner signature")
    a1 = ignition["counts"]["a1_only"]["train"]
    if ignition["a1"]["snapshot"] != a1_approval["predicted_snapshot_id"]:
        raise ValueError("the measured A1 token counts do not bind the owner-signed admission snapshot")
    v1 = ignition["counts"]["v1"]["train"]
    v1_tokens = sum(v1["unique_tokens"].values())
    v1_targets = sum(v1["unique_supervised_positions"].values())
    a1_tokens = sum(a1["unique_tokens"].values())
    a1_targets = sum(a1["unique_supervised_positions"].values())
    a1_snapshot_path = Path("data/f3/snapshots") / a1_approval["predicted_snapshot_id"]
    extension_totals = extension["token_counts"]["all"]
    return {
        "repo": REPO,
        "revision": REVISION,
        "repo_visibility": "public at audit time; conflicts with project policy requiring private corpus",
        "accepted_split_counts": accepted["splits"],
        "accepted_total_documents": accepted["total"],
        "approved_train_documents": len(rows),
        "training_unique_token_positions": counts["token_positions"],
        "training_supervised_next_token_targets": counts["next_token_targets"],
        "token_count_semantics": "token positions across distinct, deduplicated documents; not distinct vocabulary IDs",
        "train_tokens_by_domain": dict(sorted(tokens_by_domain.items())),
        "train_tokens_by_source": dict(sorted(tokens_by_source.items())),
        "record_statuses": by_field,
        "missing_record_evidence_counts": missing,
        "distinct_document_ids": len({r["document_id"] for r in rows}),
        "distinct_curated_text_hashes": len({r["curated_sha256"] for r in rows}),
        "distinct_family_ids": len({r["family_id"] for r in rows}),
        "curated_text_hash_mismatches": content_hash_mismatches,
        "top_level_release_manifest_admitted": published_release["admitted"],
        "top_level_release_manifest_pending": published_release["pending_review"],
        "top_level_snapshot_documents": frozen["statistics"]["documents"],
        "training_audit_extension_documents": extension_totals["documents"],
        "training_audit_extension_token_positions": extension_totals["tokens"],
        "training_audit_extension_supervised_targets": extension_totals["supervised_tokens"],
        "training_audit_frozen_snapshot": extension["frozen_snapshot"],
        "combined_v1_plus_extension_token_positions": v1_tokens + extension_totals["tokens"],
        "combined_v1_plus_extension_supervised_targets": v1_targets + extension_totals["supervised_tokens"],
        "tokenizer_model_sha256": sha(tokenizer_path),
        "tokenizer_binding_snapshot": tokenizer_manifest["snapshot"],
        "currently_approved_frozen_v1": {
            "snapshot_id": "1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb",
            "train_documents": v1["documents"],
            "unique_token_positions": v1_tokens,
            "unique_next_token_targets": v1_targets,
            "token_counts_are_positions_across_deduplicated_documents": True,
            "train_ready_under_local_fail_closed_schema": True,
        },
        "signed_a1_admission_not_locally_frozen": {
            "snapshot_id": a1_approval["predicted_snapshot_id"],
            "approval_sha256": sha(approval_path),
            "signer": a1_approval["signer"],
            "signed_on": a1_approval["signed_on"],
            "checklist_attested": a1_approval.get("checklist_attested"),
            "train_documents": a1["documents"],
            "unique_token_positions": a1_tokens,
            "unique_next_token_targets": a1_targets,
            "snapshot_present_locally": a1_snapshot_path.is_dir(),
            "frozen_snapshot_verified_locally": False,
            "counts_are_positions_across_deduplicated_documents": True,
            "training_ready": False,
            "training_blocker": (
                "owner-signed A1 admission is not backed by a locally available, independently verified frozen snapshot"
            ),
        },
        "cumulative_signed_owner_approved_train_material": {
            "unique_token_positions": v1_tokens + a1_tokens,
            "unique_next_token_targets": v1_targets + a1_targets,
            "token_counts_are_positions_across_deduplicated_documents": True,
            "training_ready_snapshot_positions": v1_tokens,
            "training_ready_snapshot_targets": v1_targets,
            "unfrozen_signed_admission_positions": a1_tokens,
            "unfrozen_signed_admission_targets": a1_targets,
        },
        "train_parquet_sha256": sha(train_path),
        "metadata_sha256": {str(p.relative_to(metadata)): sha(p) for p in sorted(metadata.rglob("*.json"))},
        "manifest_conflict": {
            "accepted_audit_train": accepted["splits"]["train"],
            "release_manifest_admitted": published_release["admitted"],
            "top_level_snapshot_documents": frozen["statistics"]["documents"],
            "details": (
                "current accepted/train data contains v1 plus a 3,445-document extension, while top-level "
                "release and snapshot manifests still describe v1's 1,162 documents"
            ),
        },
        "train_ready_under_local_fail_closed_schema": False,
        "train_ready_reasons": [
            "3,445 extension rows lack explicit synthetic_status=not_synthetic",
            "3,445 extension rows lack review_evidence and raw_sha256 in the accepted train records",
            "top-level accepted/release/snapshot manifests disagree on the canonical release",
            "canonical corpus repository is public while repository policy requires private storage",
            "the 4,413-row accepted table has not been wrapped in a new verified frozen snapshot",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/quarantine/rina-genesis-canonical-20261204"))
    ap.add_argument("--output", type=Path, default=Path("research/genesis-27m/corpus-audit.json"))
    args = ap.parse_args()
    result = audit(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "revision",
                    "approved_train_documents",
                    "training_unique_token_positions",
                    "training_supervised_next_token_targets",
                    "train_ready_under_local_fail_closed_schema",
                )
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
