# ruff: noqa: E501
"""Can the frozen F3-A BPE-8192 tokenizer (unchanged token identities) support the F3-B corpus? Measurement only, CPU.

Inputs: the F3-A tokenizer + snapshot (identity checked against the signed hashes) and the quarantined F3-B candidates
(``data/f3/<source>/candidates.jsonl`` stage ``acquired`` with their extracted text, curated by the unchanged curation rules).
Reports compression (bytes/token), coverage (characters covered by non-unknown pieces), unknown tokens, byte-fallback pieces,
round-trip failures, and unigram distribution shift of the new text relative to the F3-A train split. Nothing is fitted, written to a
corpus, or approved; quarantined text is only read. Output: research/f3b/tokenizer-eval.json.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from rina.data.learning.tokenizer import Tokenizer, digest
from rina.data.scale.curate import curate_text

SNAPSHOT = Path("data/f3/snapshots/1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb")
TOKENIZER = Path("data/f3/tokenizer-bpe8192")
EXPECTED_MODEL_SHA256 = (
    "29302e67cef72d13d06eb02f5089d1a4627ec34bd748c6c64d7a5ceb2917bfd9"  # bound by research/f3a/authorization.json
)
HF_DATA = Path("data/f3/hf/data")
SOURCES = (
    "pmc-oa-cloud",
    "govinfo-bills-118-scale",
    "cpython-docs-v3-10-0",
    "standard-ebooks-github",
    "python-peps-02d07ca",
    "python-devguide-7dcba58",
)
OUT = Path("research/f3b/tokenizer-eval-v2.json")  # tokenizer-eval.json (first F3-B session) is preserved unchanged
BYTE_PIECE = re.compile(r"^<0x[0-9A-F]{2}>$")
TARGET_POSITIONS = 40_000_000


def group_stats(tok, texts):
    g = dict(
        documents=0,
        bytes=0,
        characters=0,
        tokens=0,
        unknown=0,
        byte_fallback_pieces=0,
        roundtrip_failures=0,
        covered_characters=0,
    )
    counts: Counter = Counter()
    for t in texts:
        proto = tok.sp.encode(t, out_type="immutable_proto")
        ids = [p.id for p in proto.pieces]
        g["documents"] += 1
        g["bytes"] += len(t.encode())
        g["characters"] += len(t)
        g["tokens"] += len(ids)
        g["unknown"] += ids.count(tok.sp.unk_id())
        g["byte_fallback_pieces"] += sum(bool(BYTE_PIECE.match(p.piece)) for p in proto.pieces)
        g["roundtrip_failures"] += tok.decode(ids) != t
        g["covered_characters"] += sum(len(p.surface) for p in proto.pieces if p.id != tok.sp.unk_id())
        counts.update(ids)
    g["bytes_per_token"] = g["bytes"] / max(1, g["tokens"])
    g["coverage"] = g["covered_characters"] / max(1, g["characters"])
    g["unknown_rate"] = g["unknown"] / max(1, g["tokens"])
    g["byte_fallback_rate"] = g["byte_fallback_pieces"] / max(1, g["tokens"])
    return g, counts


def load_new() -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = {}
    for sid in SOURCES:
        cand = Path("data/f3") / sid / "candidates.jsonl"
        if not cand.is_file():
            continue
        for line in cand.read_text().splitlines():
            c = json.loads(line)
            if c["stage"] != "acquired" or not c.get("text_sha256"):
                continue
            text = (Path("data/f3") / sid / "extracted" / f"{c['text_sha256']}.txt").read_text(encoding="utf-8")
            try:
                text, _ = curate_text(text, sid)
            except ValueError:
                continue
            out.setdefault(c["domain"], []).append((sid, text))
    return out


def unigram_cross_entropy(counts: Counter, reference: Counter, vocab: int) -> float:
    """Nats/token of ``counts`` under the add-one-smoothed ``reference`` unigram distribution."""
    total = sum(reference.values()) + vocab
    n = sum(counts.values())
    return -sum(c * math.log((reference[i] + 1) / total) for i, c in counts.items()) / max(1, n)


def main() -> int:
    tok = Tokenizer(TOKENIZER, SNAPSHOT)
    model_sha = digest(TOKENIZER / "tokenizer.model")
    report: dict = {
        "tokenizer": {
            "model_sha256": model_sha,
            "bound_sha256": EXPECTED_MODEL_SHA256,
            "identity_unchanged": model_sha == EXPECTED_MODEL_SHA256,
            "vocab": tok.sp.vocab_size(),
            "pad_id": tok.pad_id,
            "unk_id": tok.sp.unk_id(),
            "algorithm": "SentencePiece BPE (frozen F3-A fit on the F3-A train split only; not refitted)",
        },  # fmt: skip
    }
    if not report["tokenizer"]["identity_unchanged"]:
        raise SystemExit("tokenizer model differs from the signed F3-A hash")
    train, validation = [], []
    for p in sorted(HF_DATA.glob("train-*.jsonl")):
        train += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
    for p in sorted(HF_DATA.glob("validation-*.jsonl")):
        validation += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
    base: dict = {}
    train_counts: Counter = Counter()
    for domain in sorted({r["domain"] for r in train}):
        g, c = group_stats(tok, [r["text"] for r in train if r["domain"] == domain])
        base[domain] = g
        train_counts.update(c)
    report["f3a_train_reference"] = base
    new = load_new()
    report["f3b_candidates"] = {}
    all_new: Counter = Counter()
    totals = dict(
        documents=0,
        bytes=0,
        tokens=0,
        unknown=0,
        byte_fallback_pieces=0,
        roundtrip_failures=0,
        characters=0,
        covered_characters=0,
    )
    for domain, items in sorted(new.items()):
        g, c = group_stats(tok, [t for _, t in items])
        g["unigram_cross_entropy_under_f3a_train_nats"] = unigram_cross_entropy(c, train_counts, tok.sp.vocab_size())
        g["f3a_train_domain_bytes_per_token"] = base.get(domain, {}).get("bytes_per_token")
        g["distinct_token_ids_used"] = len(c)
        g["by_source_documents"] = dict(Counter(s for s, _ in items))
        report["f3b_candidates"][domain] = g
        all_new.update(c)
        for k in totals:
            totals[k] += g[k]
    vref, _ = group_stats(tok, [r["text"] for r in validation])
    report["f3a_validation_reference"] = {
        "bytes_per_token": vref["bytes_per_token"],
        "unigram_cross_entropy_under_f3a_train_nats": None,
    }
    totals["bytes_per_token"] = totals["bytes"] / max(1, totals["tokens"])
    totals["coverage"] = totals["covered_characters"] / max(1, totals["characters"])
    totals["unknown_rate"] = totals["unknown"] / max(1, totals["tokens"])
    report["f3b_candidates_total"] = totals
    f3a_tokens = sum(g["tokens"] for g in base.values())
    f3a_positions = f3a_tokens - sum(g["documents"] for g in base.values())
    new_positions = totals["tokens"] - totals["documents"]
    report["f3b_progress"] = {
        "target_unique_supervised_positions": TARGET_POSITIONS,
        "f3a_train_unique_supervised_positions": f3a_positions,
        "quarantined_candidate_supervised_positions": new_positions,
        "note": "candidates are quarantined: not reviewed, not admitted, not frozen. They count toward the target only after human review, a newly signed rule and a freeze; duplicates and held-out leakage will reduce them.",  # fmt: skip
        "best_case_if_all_admitted": f3a_positions + new_positions,
        "remaining_to_target_best_case": max(0, TARGET_POSITIONS - f3a_positions - new_positions),
    }
    report["decision_inputs"] = {
        "unknown_tokens_total": totals["unknown"],
        "roundtrip_failures_total": totals["roundtrip_failures"],
        "coverage_min_over_domains": min((g["coverage"] for g in report["f3b_candidates"].values()), default=None),
        "bytes_per_token_ratio_new_over_f3a_by_domain": {
            d: g["bytes_per_token"] / g["f3a_train_domain_bytes_per_token"]
            for d, g in report["f3b_candidates"].items()
            if g["f3a_train_domain_bytes_per_token"]
        },  # fmt: skip
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report["decision_inputs"], indent=1), json.dumps(report["f3b_progress"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
