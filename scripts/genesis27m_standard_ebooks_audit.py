"""Measure Standard Ebooks intake candidates without exporting source text or approving records."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(candidate_log: Path, extracted: Path, tokenizer_path: Path, run_path: Path | None) -> dict:
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    if processor.vocab_size() != 8192:
        raise ValueError("audit requires the preserved 8,192-piece tokenizer")

    stage_counts = collections.Counter()
    problem_counts = collections.Counter()
    acquired_by_digest: dict[str, dict] = {}
    acquired_records = 0
    for line in candidate_log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("source_id") != "standard-ebooks-github":
            raise ValueError("candidate log contains an unexpected source")
        stage_counts[record.get("stage", "unknown")] += 1
        problem_counts.update(record.get("problems", []))
        if record.get("stage") != "acquired":
            continue
        acquired_records += 1
        text_hash = record.get("text_sha256")
        if not isinstance(text_hash, str) or len(text_hash) != 64:
            raise ValueError(f"acquired candidate {record.get('unit_id')} has no content digest")
        acquired_by_digest.setdefault(text_hash, record)

    token_positions = 0
    next_token_targets = 0
    utf8_bytes = 0
    unique_chars = 0
    unknown_tokens = 0
    roundtrip_failures = 0
    for text_hash, record in acquired_by_digest.items():
        path = extracted / f"{text_hash}.txt"
        if sha256(path) != text_hash:
            raise ValueError(f"extracted candidate digest mismatch: {record.get('unit_id')}")
        text = path.read_text(encoding="utf-8")
        if len(text) != record.get("text_chars"):
            raise ValueError(f"extracted candidate character count mismatch: {record.get('unit_id')}")
        ids = processor.encode(text, out_type=int)
        decoded = processor.decode(ids)
        token_positions += len(ids)
        next_token_targets += max(0, len(ids) - 1)
        utf8_bytes += len(text.encode("utf-8"))
        unique_chars += len(text)
        unknown_tokens += sum(token_id == processor.unk_id() for token_id in ids)
        roundtrip_failures += decoded != text

    run = json.loads(run_path.read_text(encoding="utf-8")) if run_path else None
    acquired_rows = int(stage_counts["acquired"])
    if run is not None and int(run.get("acquired", -1)) != acquired_rows:
        raise ValueError("candidate log acquired-row count differs from the completed run report")

    return {
        "schema": "rina-genesis27m-standard-ebooks-candidate-audit-v1",
        "training_eligible": False,
        "human_approval_status": "not reviewed; no records admitted",
        "output_contains_source_text": False,
        "source_id": "standard-ebooks-github",
        "candidate_log": {"path": str(candidate_log), "sha256": sha256(candidate_log)},
        "run_report": {"path": str(run_path), "sha256": sha256(run_path)} if run_path else None,
        "tokenizer": {"path": str(tokenizer_path), "sha256": sha256(tokenizer_path), "vocabulary_size": 8192},
        "records": {
            "candidate_rows_by_stage": dict(sorted(stage_counts.items())),
            "acquired_records": acquired_records,
            "unique_extracted_texts": len(acquired_by_digest),
            "exact_duplicate_acquired_records": acquired_records - len(acquired_by_digest),
        },
        "deduplicated_candidate_text_measurements": {
            "utf8_bytes": utf8_bytes,
            "characters": unique_chars,
            "token_positions": token_positions,
            "within_document_next_token_targets": next_token_targets,
            "unknown_tokens": unknown_tokens,
            "unknown_token_rate": unknown_tokens / max(1, token_positions),
            "exact_decode_roundtrip_failures": roundtrip_failures,
            "tokens_per_utf8_byte": token_positions / max(1, utf8_bytes),
        },
        "candidate_problem_flags": dict(sorted(problem_counts.items())),
        "rights_scope": "US-only public-domain basis; non-US status is not established",
        "admission_gates": [
            "per-work human review of rights evidence and third-party rights markers",
            "human authorship and edition provenance review",
            "privacy/content review and split-family deduplication",
            "owner-signed ReviewDecision and immutable snapshot before training",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-log", type=Path, required=True)
    parser.add_argument("--extracted", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--run-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.candidate_log, args.extracted, args.tokenizer, args.run_report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "records": report["records"],
                "candidate_token_positions": report["deduplicated_candidate_text_measurements"]["token_positions"],
                "training_eligible": report["training_eligible"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
