"""Reproduce the pinned canonical audit and verify the frozen owner-approved corpus.

The latest Hub candidate is read from ``data/quarantine``. The owner-approved
training count is remeasured from its locally frozen, content-addressed snapshot
through the sanctioned snapshot loader. This script emits metadata only; it
never approves, freezes, or exports the corpus.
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

    from rina.data.snapshots import load_snapshot, verify_snapshot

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
    freeze_report_path = Path("research/first-intelligence/corpus/freeze-report.json")
    freeze_report = json.loads(freeze_report_path.read_text(encoding="utf-8"))
    if not a1_snapshot_path.is_dir():
        raise ValueError(f"signed A1 snapshot is missing: {a1_snapshot_path}")
    snapshot_problems = verify_snapshot(a1_snapshot_path)
    if snapshot_problems:
        raise ValueError("signed A1 snapshot failed verification: " + "; ".join(snapshot_problems))
    if (
        freeze_report.get("snapshot") != a1_approval["predicted_snapshot_id"]
        or freeze_report.get("predicted_snapshot_id_matched") is not True
        or freeze_report.get("verify_problems") != []
    ):
        raise ValueError("freeze report does not verify the owner-signed predicted snapshot")
    a1_manifest_path = a1_snapshot_path / "manifest.json"
    a1_manifest = json.loads(a1_manifest_path.read_text(encoding="utf-8"))
    a1_manifest_sha256 = sha(a1_manifest_path)
    a1_tokenizer_dir = Path("data/f3/tokenizer-bpe8192-a1")
    a1_tokenizer_manifest_path = a1_tokenizer_dir / "manifest.json"
    a1_tokenizer_model_path = a1_tokenizer_dir / "tokenizer.model"
    a1_tokenizer_manifest = json.loads(a1_tokenizer_manifest_path.read_text(encoding="utf-8"))
    if (
        a1_tokenizer_manifest.get("snapshot") != a1_approval["predicted_snapshot_id"]
        or a1_tokenizer_manifest.get("snapshot_manifest_sha256") != a1_manifest_sha256
        or a1_tokenizer_manifest.get("model_sha256") != sha(a1_tokenizer_model_path)
        or a1_tokenizer_manifest.get("model_sha256") != sha(tokenizer_path)
        or a1_tokenizer_manifest.get("tokenizer_refit") is not False
    ):
        raise ValueError("preserved tokenizer manifest is not bound to the verified A1 snapshot")
    a1_table = load_snapshot(a1_snapshot_path)
    a1_rows = a1_table.to_pylist()
    a1_train_rows = [row for row in a1_rows if row["split"] == "train"]
    a1_sp = spm.SentencePieceProcessor(model_file=str(a1_tokenizer_model_path))
    a1_train_positions = 0
    a1_train_targets = 0
    a1_positions_by_domain = collections.Counter()
    a1_targets_by_domain = collections.Counter()
    for row in a1_train_rows:
        n = len(a1_sp.encode(row["text"], out_type=int))
        a1_train_positions += n
        targets = max(0, n - 1)
        a1_train_targets += targets
        a1_positions_by_domain[row["domain"]] += n
        a1_targets_by_domain[row["domain"]] += targets
    if len(a1_train_rows) != a1_manifest["statistics"]["by_split"]["train"]:
        raise ValueError("verified snapshot train row count differs from its manifest")
    if (a1_train_positions, a1_train_targets) != (v1_tokens + a1_tokens, v1_targets + a1_targets):
        raise ValueError("re-tokenized frozen snapshot counts differ from the signed v1+A1 audit totals")
    extension_totals = extension["token_counts"]["all"]
    return {
        "latest_hub_candidate_repo": REPO,
        "latest_hub_candidate_revision": REVISION,
        "latest_hub_candidate_repo_visibility": (
            "public at audit time; conflicts with project policy requiring private corpus"
        ),
        "latest_hub_candidate_split_counts": accepted["splits"],
        "latest_hub_candidate_total_documents_including_unassigned": accepted["total"],
        "latest_hub_candidate_accepted_train_rows_not_eligible": len(rows),
        "latest_hub_candidate_train_token_positions_not_eligible": counts["token_positions"],
        "latest_hub_candidate_train_next_token_targets_not_eligible": counts["next_token_targets"],
        "token_count_semantics": "token positions across distinct, deduplicated documents; not distinct vocabulary IDs",
        "latest_hub_candidate_train_tokens_by_domain": dict(sorted(tokens_by_domain.items())),
        "latest_hub_candidate_train_tokens_by_source": dict(sorted(tokens_by_source.items())),
        "latest_hub_candidate_record_statuses": by_field,
        "latest_hub_candidate_missing_record_evidence_counts": missing,
        "latest_hub_candidate_distinct_document_ids": len({r["document_id"] for r in rows}),
        "latest_hub_candidate_distinct_curated_text_hashes": len({r["curated_sha256"] for r in rows}),
        "latest_hub_candidate_distinct_family_ids": len({r["family_id"] for r in rows}),
        "latest_hub_candidate_curated_text_hash_mismatches": content_hash_mismatches,
        "latest_hub_candidate_release_manifest_admitted": published_release["admitted"],
        "latest_hub_candidate_release_manifest_pending": published_release["pending_review"],
        "latest_hub_candidate_snapshot_manifest_documents": frozen["statistics"]["documents"],
        "latest_hub_candidate_training_audit_extension_documents": extension_totals["documents"],
        "latest_hub_candidate_training_audit_extension_token_positions": extension_totals["tokens"],
        "latest_hub_candidate_training_audit_extension_supervised_targets": extension_totals["supervised_tokens"],
        "latest_hub_candidate_training_audit_frozen_snapshot": extension["frozen_snapshot"],
        "latest_hub_candidate_combined_v1_plus_extension_token_positions": v1_tokens + extension_totals["tokens"],
        "latest_hub_candidate_combined_v1_plus_extension_supervised_targets": v1_targets
        + extension_totals["supervised_tokens"],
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
        "owner_signed_frozen_v1_plus_a1": {
            "snapshot_id": a1_approval["predicted_snapshot_id"],
            "approval_sha256": sha(approval_path),
            "freeze_report_sha256": sha(freeze_report_path),
            "snapshot_manifest_sha256": a1_manifest_sha256,
            "snapshot_parquet_sha256": a1_manifest["parquet_sha256"],
            "source_manifest_sha256": a1_manifest["source_manifest_sha256"],
            "tokenizer_manifest_sha256": sha(a1_tokenizer_manifest_path),
            "tokenizer_model_sha256": a1_tokenizer_manifest["model_sha256"],
            "signer": a1_approval["signer"],
            "signed_on": a1_approval["signed_on"],
            "checklist_attested": a1_approval.get("checklist_attested"),
            "train_documents": len(a1_train_rows),
            "validation_documents": a1_manifest["statistics"]["by_split"]["validation"],
            "test_documents": a1_manifest["statistics"]["by_split"]["test"],
            "unique_token_positions": a1_train_positions,
            "unique_next_token_targets": a1_train_targets,
            "token_positions_by_domain": dict(sorted(a1_positions_by_domain.items())),
            "next_token_targets_by_domain": dict(sorted(a1_targets_by_domain.items())),
            "snapshot_present_locally": True,
            "frozen_snapshot_verified_locally": True,
            "verify_problems": snapshot_problems,
            "counts_are_positions_across_deduplicated_documents": True,
            "training_ready_under_local_fail_closed_schema": True,
            "training_authorization_still_required": True,
        },
        "cumulative_owner_signed_frozen_train_material": {
            "unique_token_positions": v1_tokens + a1_tokens,
            "unique_next_token_targets": v1_targets + a1_targets,
            "token_counts_are_positions_across_deduplicated_documents": True,
            "training_ready_snapshot_positions": a1_train_positions,
            "training_ready_snapshot_targets": a1_train_targets,
            "unfrozen_signed_admission_positions": 0,
            "unfrozen_signed_admission_targets": 0,
            "snapshot_manifest_sha256": a1_manifest_sha256,
        },
        "latest_hub_candidate_train_parquet_sha256": sha(train_path),
        "metadata_sha256": {str(p.relative_to(metadata)): sha(p) for p in sorted(metadata.rglob("*.json"))},
        "latest_hub_candidate_manifest_conflict": {
            "accepted_audit_train": accepted["splits"]["train"],
            "release_manifest_admitted": published_release["admitted"],
            "top_level_snapshot_documents": frozen["statistics"]["documents"],
            "details": (
                "current accepted/train data contains v1 plus a 3,445-document extension, while top-level "
                "release and snapshot manifests still describe v1's 1,162 documents"
            ),
        },
        "latest_hub_candidate_train_ready_under_local_fail_closed_schema": False,
        "latest_hub_candidate_train_ready_blockers": [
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
                    "latest_hub_candidate_revision",
                    "latest_hub_candidate_accepted_train_rows_not_eligible",
                    "latest_hub_candidate_train_token_positions_not_eligible",
                    "latest_hub_candidate_train_next_token_targets_not_eligible",
                    "latest_hub_candidate_train_ready_under_local_fail_closed_schema",
                )
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
