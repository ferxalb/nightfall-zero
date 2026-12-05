"""Stream, screen, and audit targeted Common Pile subsets into local quarantine.

All downloaded text stays under gitignored ``data/quarantine/human-language-candidates/common-pile``.
This script never approves or freezes records; it emits a metadata-only audit
report for human rights, authorship, and privacy review.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import urllib.request
import zlib
from pathlib import Path

from rina.data.learning.conversations import contact_pattern_flags

SOURCES = (
    {
        "name": "pressbooks_filtered",
        "repo": "common-pile/pressbooks_filtered",
        "revision": "1a1d3b50d77f834370f8eb4c0d174668dd1676bb",
        "filename": "pressbooks-0000.json.gz",
        "domain": "natural_sciences",
    },
    {
        "name": "libretexts_filtered",
        "repo": "common-pile/libretexts_filtered",
        "revision": "70388bca52b4a93515e14b1d56618fd7944988fd",
        "filename": "libretexts-0000.json.gz",
        "domain": "natural_sciences",
    },
    {
        "name": "public_domain_review_filtered",
        "repo": "common-pile/public_domain_review_filtered",
        "revision": "efc7f21259d069a27d6ca3655f74fda969f82b01",
        "filename": "public-domain-review-0000.json.gz",
        "domain": "narrative_essays",
    },
)

SYNTHETIC_RE = re.compile(
    r"as an ai(?: language model)?\b|\bchatgpt\b|\bgpt-[34]\b|large language model|"
    r"generated (?:by|with) (?:an? )?(?:ai|llm|language model)",
    re.IGNORECASE,
)


def normalize_license(raw: str) -> str | None:
    text = (raw or "").lower()
    if "noncommercial" in text or "by-nc" in text or "noderivatives" in text or "by-nd" in text:
        return None
    if "creativecommons.org/licenses/by-sa/4.0" in text:
        return "CC-BY-SA-4.0"
    if "creativecommons.org/licenses/by/4.0" in text:
        return "CC-BY-4.0"
    if "creativecommons.org/licenses/by/3.0" in text:
        return "CC-BY-3.0"
    if "creativecommons.org/publicdomain/zero/1.0" in text or "cc0" in text:
        return "CC0-1.0"
    if "public domain" in text:
        return "PD"
    return None


def iter_stream_jsonl_gz(url: str):
    """Yield parsed JSON objects from a remote .json.gz stream without downloading the full archive."""
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf = ""
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 - fixed https HF host
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            buf += decomp.decompress(chunk).decode("utf-8", errors="replace")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                if line.strip():
                    yield json.loads(line)
        tail = decomp.flush().decode("utf-8", errors="replace")
        if tail:
            buf += tail
        for line in buf.splitlines():
            if line.strip():
                yield json.loads(line)


def acquire_source(source: dict, out_dir: Path, processor, *, max_tokens: int, max_records: int) -> dict:
    url = f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}/{source['filename']}"
    source_dir = out_dir / source["name"]
    source_dir.mkdir(parents=True, exist_ok=True)
    records_path = source_dir / "records.jsonl"

    seen_hashes: set[str] = set()
    counts = collections.Counter()
    licenses = collections.Counter()
    tokens = targets = utf8_bytes = unknown_tokens = roundtrip_failures = 0

    with records_path.open("w", encoding="utf-8") as out:
        for raw in iter_stream_jsonl_gz(url):
            counts["streamed"] += 1
            text = str(raw.get("text") or "")
            if len(text.strip()) < 100:
                counts["rejected_too_short"] += 1
                continue
            meta = raw.get("metadata") or {}
            lic = normalize_license(str(meta.get("license") or ""))
            if lic is None:
                counts["rejected_license"] += 1
                continue
            author = str(meta.get("author") or raw.get("author") or "").strip()
            canonical_url = str(meta.get("url") or meta.get("book_url") or "").strip()
            if not author or not canonical_url:
                counts["rejected_missing_provenance"] += 1
                continue
            if SYNTHETIC_RE.search(text):
                counts["rejected_synthetic_marker"] += 1
                continue
            if contact_pattern_flags(text):
                counts["rejected_contact_pattern"] += 1
                continue
            text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if text_sha256 in seen_hashes:
                counts["rejected_exact_duplicate"] += 1
                continue
            seen_hashes.add(text_sha256)

            ids = processor.encode(text, out_type=int)
            if not ids:
                continue
            tokens += len(ids)
            targets += max(0, len(ids) - 1)
            utf8_bytes += len(text.encode("utf-8"))
            unknown_tokens += sum(tid == processor.unk_id() for tid in ids)
            roundtrip_failures += processor.decode(ids) != text
            licenses[lic] += 1
            counts["accepted_candidate"] += 1

            record = {
                "document_id": f"cp-{source['name']}-{text_sha256[:16]}",
                "source_id": f"common-pile/{source['name']}",
                "source_revision": source["revision"],
                "domain": source["domain"],
                "author": author,
                "license_id": lic,
                "canonical_url": canonical_url,
                "book_url": str(meta.get("book_url") or ""),
                "title": str(meta.get("title") or ""),
                "provenance": str(meta.get("provenance") or ""),
                "text_sha256": text_sha256,
                "token_positions": len(ids),
                "text": text,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            if tokens >= max_tokens or counts["accepted_candidate"] >= max_records:
                break

    return {
        "repo": source["repo"],
        "revision": source["revision"],
        "filename": source["filename"],
        "domain": source["domain"],
        "counts": dict(sorted(counts.items())),
        "licenses": dict(sorted(licenses.items())),
        "candidate_token_positions": tokens,
        "candidate_next_token_targets": targets,
        "utf8_bytes": utf8_bytes,
        "tokens_per_utf8_byte": tokens / max(1, utf8_bytes),
        "unknown_tokens": unknown_tokens,
        "exact_decode_roundtrip_failures": roundtrip_failures,
        "quarantine_file": str(records_path),
        "training_eligible": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quarantine-dir",
        type=Path,
        default=Path("data/quarantine/human-language-candidates/common-pile"),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data/f3/tokenizer-bpe8192-a1/tokenizer.model"),
    )
    parser.add_argument("--max-tokens-per-source", type=int, default=2_000_000)
    parser.add_argument("--max-records-per-source", type=int, default=1_000)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research/genesis-27m/common-pile-candidate-audit-20261205.json"),
    )
    args = parser.parse_args()

    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    if processor.vocab_size() != 8192:
        raise ValueError("audit requires the preserved 8,192-piece tokenizer")

    results = {}
    total_tokens = 0
    total_targets = 0
    for source in SOURCES:
        res = acquire_source(
            source,
            args.quarantine_dir,
            processor,
            max_tokens=args.max_tokens_per_source,
            max_records=args.max_records_per_source,
        )
        results[source["name"]] = res
        total_tokens += res["candidate_token_positions"]
        total_targets += res["candidate_next_token_targets"]

    report = {
        "schema": "rina-genesis27m-common-pile-candidate-audit-v1",
        "training_eligible": False,
        "human_approval_status": "not reviewed; quarantined candidates only",
        "output_contains_source_text": False,
        "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        "total_candidate_token_positions": total_tokens,
        "total_candidate_next_token_targets": total_targets,
        "sources": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "total_candidate_token_positions": total_tokens,
                "total_candidate_next_token_targets": total_targets,
                "sources": {k: v["candidate_token_positions"] for k, v in results.items()},
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
