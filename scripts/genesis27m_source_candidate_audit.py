"""Audit pinned OASST1 and Dolly candidates without exporting their text.

Inputs must already exist in ``data/quarantine/human-language-candidates``.
The output contains only hashes, counts, and tokenizer-coverage aggregates; it
does not approve or freeze any source records for training.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

OASST_REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
DOLLY_REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tokenizer_coverage(texts: list[str], processor) -> dict:
    tokens = byte_count = roundtrip_failures = unknown_tokens = 0
    for text in texts:
        ids = processor.encode(text, out_type=int)
        tokens += len(ids)
        byte_count += len(text.encode("utf-8"))
        unknown_tokens += sum(token_id == processor.unk_id() for token_id in ids)
        roundtrip_failures += processor.decode(ids) != text
    markers = {
        marker: len(processor.encode(marker, out_type=int))
        for marker in ("<|system|>\n", "<|user|>\n", "<|assistant|>\n", "\n<|end_turn|>\n")
    }
    return {
        "texts": len(texts),
        "utf8_bytes": byte_count,
        "token_positions": tokens,
        "tokens_per_utf8_byte": tokens / max(1, byte_count),
        "mean_utf8_bytes_per_token": byte_count / max(1, tokens),
        "unknown_tokens": unknown_tokens,
        "unknown_token_rate": unknown_tokens / max(1, tokens),
        "exact_decode_roundtrip_failures": roundtrip_failures,
        "role_marker_piece_counts": markers,
    }


def audit(root: Path, tokenizer_path: Path) -> dict:
    import sentencepiece as spm

    from rina.data.learning.conversations import contact_pattern_flags, oasst1_branches

    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    if processor.vocab_size() != 8192:
        raise ValueError("candidate audit requires the preserved 8,192-piece tokenizer")
    oasst_root = root / "oasst1" / "data"
    oasst_splits = {}
    oasst_examples = {}
    oasst_messages = {}
    for split in ("train", "validation"):
        path = next(oasst_root.glob(f"{split}-*.parquet"))
        rows = pq.read_table(path).to_pylist()
        examples, decisions = oasst1_branches(
            rows,
            revision=OASST_REVISION,
            license_id="Apache-2.0",
        )
        oasst_splits[split] = {
            "file_sha256": sha256(path),
            "messages": len(rows),
            "branch_decisions": decisions,
            "candidate_human_dialogue_branches": len(examples),
            "message_tree_families": len({example.conversation_id.rsplit(":", 1)[0] for example in examples}),
        }
        oasst_examples[split] = examples
        oasst_messages[split] = rows

    train_examples = oasst_examples["train"]
    unique_message_ids = {message.source_message_id for example in train_examples for message in example.messages}
    train_by_id = {row["message_id"]: row for row in oasst_messages["train"]}
    unique_text_by_hash = {
        hashlib.sha256(train_by_id[mid]["text"].encode("utf-8")).hexdigest(): train_by_id[mid]["text"]
        for mid in sorted(unique_message_ids)
    }
    unique_texts = [unique_text_by_hash[key] for key in sorted(unique_text_by_hash)]
    branch_texts = [
        f"<|{message.role}|>\n{message.text}\n<|end_turn|>\n"
        for example in train_examples
        for message in example.messages
    ]
    oasst_privacy = collections.Counter(
        flag for row in oasst_messages["train"] for flag in contact_pattern_flags(str(row.get("text", "")))
    )

    dolly_path = root / "dolly15k" / "databricks-dolly-15k.jsonl"
    dolly_rows = [json.loads(line) for line in dolly_path.read_text(encoding="utf-8").splitlines() if line]
    dolly_text_by_hash = {}
    dolly_train_candidates_by_hash = {}
    dolly_privacy = collections.Counter()
    categories = collections.Counter()
    instruction_hashes = set()
    context_rows = 0
    for row in dolly_rows:
        instruction = row.get("instruction", "")
        context = row.get("context", "")
        response = row.get("response", "")
        categories[str(row.get("category", "unknown"))] += 1
        content = "\n\n".join(x for x in (instruction, context, response) if isinstance(x, str) and x)
        record_hash = hashlib.sha256(
            json.dumps(
                [instruction.strip(), context.strip(), response.strip()],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        dolly_text_by_hash.setdefault(record_hash, content)
        contact_flags = contact_pattern_flags(content)
        dolly_privacy.update(contact_flags)
        if isinstance(context, str) and context.strip():
            context_rows += 1
        elif not contact_flags:
            pair_hash = hashlib.sha256(
                json.dumps([instruction.strip(), response.strip()], ensure_ascii=False, separators=(",", ":")).encode(
                    "utf-8"
                )
            ).hexdigest()
            dolly_train_candidates_by_hash.setdefault(pair_hash, "\n\n".join((instruction, response)))
        instruction_hashes.add(hashlib.sha256(instruction.strip().casefold().encode("utf-8")).hexdigest())

    return {
        "schema": "rina-genesis27m-source-candidate-audit-v1",
        "training_eligible": False,
        "output_contains_source_text": False,
        "tokenizer": {
            "path_role": "current canonical BPE-8192 model",
            "sha256": sha256(tokenizer_path),
            "vocabulary_size": processor.vocab_size(),
            "conversation_marker_coverage": {
                marker: processor.encode(marker, out_type=int)
                for marker in ("<|system|>\n", "<|user|>\n", "<|assistant|>\n", "\n<|end_turn|>\n")
            },
        },
        "oasst1": {
            "revision": OASST_REVISION,
            "license": "Apache-2.0 (Hub card metadata at pinned revision)",
            "human_authorship_basis": "dataset card describes human-generated and human-annotated conversations",
            "synthetic_filter": "retain only rows explicitly marked synthetic=false",
            "identity_handling": "user_id is never copied to normalized records",
            "splits": oasst_splits,
            "unique_training_messages_after_branch_filter": len(unique_message_ids),
            "unique_training_message_text_hashes": len(
                {hashlib.sha256(text.encode("utf-8")).hexdigest() for text in unique_texts}
            ),
            "branch_exposure_tokenizer_coverage": tokenizer_coverage(branch_texts, processor),
            "unique_message_tokenizer_coverage": tokenizer_coverage(unique_texts, processor),
            "privacy_pattern_flags": dict(sorted(oasst_privacy.items())),
            "manual_privacy_review_still_required": True,
        },
        "dolly15k": {
            "revision": DOLLY_REVISION,
            "license": "CC-BY-SA-3.0 (Hub card metadata at pinned revision)",
            "human_authorship_basis": (
                "dataset card says employees wrote instructions/responses and were told not to use generative AI"
            ),
            "records": len(dolly_rows),
            "distinct_instruction_hashes_casefolded": len(instruction_hashes),
            "distinct_exact_prompt_context_response_hashes": len(dolly_text_by_hash),
            "duplicate_exact_prompt_context_response_rows": len(dolly_rows) - len(dolly_text_by_hash),
            "records_with_copied_context": context_rows,
            "unique_no_context_human_pair_candidates_after_contact_filter": len(dolly_train_candidates_by_hash),
            "categories": dict(sorted(categories.items())),
            "source_file_sha256": sha256(dolly_path),
            "no_context_contact_clean_unique_pair_tokenizer_coverage": tokenizer_coverage(
                [dolly_train_candidates_by_hash[key] for key in sorted(dolly_train_candidates_by_hash)], processor
            ),
            "privacy_pattern_flags": dict(sorted(dolly_privacy.items())),
            "redistribution_requirements": (
                "retain Databricks attribution and share-alike; cited Wikipedia context needs row-level "
                "attribution review"
            ),
            "context_admission_policy": (
                "exclude all non-empty copied contexts until row-level Wikipedia page attribution is resolved"
            ),
            "manual_privacy_review_still_required": True,
            "admission_status": "quarantined candidate; no record-level privacy attestation or frozen source manifest",
        },
        "next_gates": [
            "human review of regex-flagged examples and source-specific privacy criteria",
            "resolve OASST1 Apache-2.0 card and its Common Pile provenance representation",
            "record Dolly attribution/share-alike and map copied Wikipedia context to source pages or exclude it",
            "deduplicate across source families and split by complete conversation/document family",
            "freeze normalized records with original hashes, license, revision, source URL, and reviewer evidence",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/quarantine/human-language-candidates"),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data/quarantine/rina-genesis-canonical-20261204/tokenizer.model"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research/genesis-27m/source-candidate-audit.json"),
    )
    args = parser.parse_args()
    report = audit(args.root, args.tokenizer)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "oasst1_train_human_branches": report["oasst1"]["splits"]["train"]["candidate_human_dialogue_branches"],
                "dolly15k_records": report["dolly15k"]["records"],
                "tokenizer_sha256": report["tokenizer"]["sha256"],
                "training_eligible": report["training_eligible"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
