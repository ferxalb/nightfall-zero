"""Measure a signed A1 freeze and draft the compact IGNITION-02 comparison."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from fi_corpus_a1 import plan, preview
from fi_corpus_reconcile import V1, Paths, digest_of
from infra.modal.f3a_plan import expected_usd, worst_case_usd
from infra.modal.fi_plan import SNAPSHOT_MANIFEST_SHA256, TOKENIZER_MANIFEST_SHA256
from infra.modal.plan import GPU_ID_A100_80GB, JobPlan

from rina.data.learning.fast import verified_rows
from rina.data.learning.scalable import verified_rows_scalable
from rina.data.learning.tokenizer import Tokenizer, digest

ROOT = Path("research/ignition-01/results")
LENGTH = 512
BATCH = 64
MAX_UPDATES = 200
SEED = 20261219


def document_counts(rows, tokenizer, *, windows=None):
    raw, supervised, full_rows = Counter(), Counter(), Counter()
    for row in rows:
        encoded = tokenizer.encode(row["text"])
        if tokenizer.decode(encoded) != row["text"] or tokenizer.sp.unk_id() in encoded:
            raise ValueError(f"tokenizer round trip failed for {row['document_id']}")
        if tokenizer.pad_id in encoded:
            raise ValueError(f"unexpected padding token in {row['document_id']}")
        domain = row["domain"]
        targets = max(0, len(encoded) - 1)
        raw[domain] += len(encoded)
        supervised[domain] += targets
        full_rows[domain] += targets // (LENGTH - 1)
        if windows is not None:
            windows[domain].extend(
                (row["document_id"], offset) for offset in range(0, targets - (LENGTH - 2), LENGTH - 1)
            )
    return {
        "documents": len(rows),
        "unique_tokens": dict(raw),
        "unique_supervised_positions": dict(supervised),
        "full_rows": dict(full_rows),
    }


def matched_windows(replay, fresh, quotas):
    """Return pairs of (document id, token offset) with an identical domain per row."""
    pairs = []
    for domain, count in sorted(quotas.items()):
        if not count:
            continue
        old = sorted(replay[domain], key=lambda row: digest_of([SEED, row]))
        new = sorted(fresh[domain], key=lambda row: digest_of([SEED, row]))
        if min(len(old) // 2, len(new)) < count:
            raise ValueError(f"insufficient matched windows for {domain}")
        pairs.extend((row, row) for row in old[:count])
        pairs.extend(zip(old[count : 2 * count], new[:count], strict=True))
    return sorted(pairs, key=lambda pair: digest_of([SEED, pair[0]]))


def draft(paths, tokenizer_dir, *, schedule=None):
    approval_path = paths.out / "consolidated-approval.json"
    if not approval_path.exists():
        raise PermissionError("the exact A1 list still needs owner admission")
    approval = json.loads(approval_path.read_text())
    proposed = preview(paths, *plan())
    if approval.get("status") != "SIGNED" or any(
        not str(approval.get(key) or "").strip() for key in ("signer", "statement", "signed_on", "not_synthetic_basis")
    ):
        raise PermissionError("A1 admission is unsigned")
    if (
        digest_of(approval["documents"]) != proposed["proposed_documents_sha256"]
        or approval["predicted_snapshot_id"] != proposed["predicted_snapshot_id"]
    ):
        raise ValueError("approval does not bind the reviewed A1 list")

    v1 = paths.snapshots / V1
    a1 = paths.snapshots / approval["predicted_snapshot_id"]
    if digest(v1 / "manifest.json") != SNAPSHOT_MANIFEST_SHA256:
        raise ValueError("v1 snapshot differs from IGNITION-01")
    if digest(tokenizer_dir / "manifest.json") != TOKENIZER_MANIFEST_SHA256:
        raise ValueError("tokenizer differs from IGNITION-01")
    tokenizer = Tokenizer(tokenizer_dir, v1)
    old, fresh = {}, {}
    approved = {doc["document_id"]: doc for doc in approval["documents"]}
    for split in ("train", "validation"):
        previous = {row["document_id"]: row for row in verified_rows(v1, split)}
        current = {row["document_id"]: row for row in verified_rows(a1, split)}
        if any(current.pop(key, None) != row for key, row in previous.items()):
            raise ValueError(f"frozen v1 {split} changed")
        expected = {key: row["curated_sha256"] for key, row in approved.items() if row["split"] == split}
        if {key: row["curated_sha256"] for key, row in current.items()} != expected:
            raise ValueError(f"frozen A1 {split} differs from approval")
        old[split] = list(previous.values())
        fresh[split] = list(current.values())

    windows = {"v1": defaultdict(list), "a1_only": defaultdict(list)}
    counts = {
        name: {
            split: document_counts(rows, tokenizer, windows=windows[name] if split == "train" else None)
            for split, rows in splits.items()
        }
        for name, splits in (("v1", old), ("a1_only", fresh))
    }
    replay = counts["v1"]["train"]["full_rows"]
    new = counts["a1_only"]["train"]["full_rows"]
    matched_fresh = {domain: min(n, replay.get(domain, 0) // 2) for domain, n in sorted(new.items())}
    updates = min(MAX_UPDATES, sum(matched_fresh.values()) * 2 // BATCH)
    if not updates:
        raise ValueError("insufficient fresh rows with same-domain replay for one matched update")
    # Keep the fresh share at exactly 50%. Allocate it proportionally across available domains.
    row_budget = updates * BATCH // 2
    quotas = {domain: Fraction(n * row_budget, sum(matched_fresh.values())) for domain, n in matched_fresh.items()}
    fresh_rows = {domain: int(quota) for domain, quota in quotas.items()}
    remainders = sorted(quotas, key=lambda domain: (fresh_rows[domain] - quotas[domain], domain))
    for domain in remainders[: row_budget - sum(fresh_rows.values())]:
        fresh_rows[domain] += 1
    pairs = matched_windows(windows["v1"], windows["a1_only"], fresh_rows)
    if len(pairs) != updates * BATCH:
        raise ValueError("matched schedule does not fill the registered updates")
    if schedule is not None:
        with schedule.open("x", encoding="utf-8") as stream:
            json.dump(pairs, stream, separators=(",", ":"))
    sources = {row["document_id"]: row["source_id"] for row in old["train"] + fresh["train"]}
    exposure_by_source = {
        name: dict(Counter(sources[pair[arm][0]] for pair in pairs))
        for arm, name in enumerate(("control", "candidate"))
    }
    per_arm = updates * BATCH * (LENGTH - 1)
    measured = json.loads((ROOT / "summary.json").read_text())
    throughput = measured["end_to_end_tokens_per_second"]
    training_seconds = 2 * per_arm / throughput
    job = JobPlan(
        "ignition-02-matched-pair", "gpu", GPU_ID_A100_80GB, 1, 2.0, 16.0,
        math.ceil(training_seconds) + 300, 600, 0, 0.30, 2.0,
        "US; one A100; two fixed-exposure arms; no retries; provider timeout.",
    )  # fmt: skip
    job.validate()
    storage = 0.18
    return {
        "status": "UNSIGNED_COMPUTE_DRAFT",
        "parent": json.loads((ROOT / "hugging-face.json").read_text()),
        "v1": {"snapshot": V1, "manifest_sha256": SNAPSHOT_MANIFEST_SHA256},
        "a1": {
            "snapshot": a1.name,
            "manifest_sha256": digest(a1 / "manifest.json"),
            "admission_sha256": digest(approval_path),
        },
        "tokenizer_manifest_sha256": TOKENIZER_MANIFEST_SHA256,
        "counts": counts,
        "comparison": {
            "seed": SEED,
            "paired_window_schedule_sha256": digest_of(pairs),
            "sequence_length": LENGTH,
            "batch_size": BATCH,
            "updates_per_arm": updates,
            "supervised_positions_per_arm": per_arm,
            "a1_unique_supervised_positions_in_candidate": row_budget * (LENGTH - 1),
            "per_arm_supervised_positions_by_domain": {
                domain: 2 * n * (LENGTH - 1) for domain, n in fresh_rows.items() if n
            },
            "candidate_fresh_rows_by_domain": {domain: n for domain, n in fresh_rows.items() if n},
            "windows_by_arm_and_source": exposure_by_source,
            "precision": "fp32",
            "generation_tokens": 96,
        },
        "planning": {
            "measured_ignition_01_end_to_end_targets_per_second": throughput,
            "projected_matched_pair_seconds_at_that_rate": round(training_seconds, 2),
            "gpu_plan_sha256": job.digest(),
            "gpu_timeout_seconds": job.timeout_s,
            "pair_expected_usd_with_storage": round(expected_usd(job) + storage, 6),
            "pair_projected_max_usd_with_storage": round(worst_case_usd(job) + storage, 6),
            "pricing": "historical Modal rates; refresh before signing",
            "separate_bounds_required": ["input staging", "CPU executable-code evaluation"],
        },
    }


def acquisition_gaps(snapshot, tokenizer_dir):
    tokenizer = Tokenizer(tokenizer_dir, V1)
    if digest(tokenizer_dir / "manifest.json") != TOKENIZER_MANIFEST_SHA256:
        raise ValueError("expected the unchanged IGNITION-01 tokenizer")
    counts = document_counts(verified_rows_scalable(snapshot, "train"), tokenizer)
    by_domain = counts["unique_tokens"]
    shares = {"narrative and essays": 45, "programming": 35, "natural sciences": 18, "legal": 2}
    return {
        "snapshot": snapshot.name,
        "tokenizer_manifest_sha256": TOKENIZER_MANIFEST_SHA256,
        "counts": counts,
        "train_tokens": sum(by_domain.values()),
        "additional_tokens_by_target_and_domain": {
            target: {
                domain: max(0, target * share // 100 - by_domain.get(domain, 0)) for domain, share in shares.items()
            }
            for target in (50_000_000, 100_000_000)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--acquisition-gaps", metavar="SNAPSHOT", type=Path)
    parser.add_argument("--schedule", type=Path, help="write private paired window references to a new file")
    args = parser.parse_args()
    if args.acquisition_gaps:
        print(json.dumps(acquisition_gaps(args.acquisition_gaps, args.tokenizer), indent=2))
        return
    result = draft(Paths(), args.tokenizer, schedule=args.schedule)
    raw = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    print(json.dumps({**result, "draft_sha256": hashlib.sha256(raw).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
