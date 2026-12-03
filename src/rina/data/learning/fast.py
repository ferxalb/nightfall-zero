# ruff: noqa: E501
"""F3-A data helpers (no torch): verified loader without the quadratic audit, memoizing tokenizer, exact accounting.

``packing.rows`` re-runs a quadratic near-duplicate audit (about 290 s at 1,162 documents) on EVERY call. That audit is a
property of the frozen snapshot (a content address) and was measured twice on snapshot 1c148df3... (0 near-duplicate pairs
>= 0.8 spanning splits; research/f3/corpus-20261203/frozen/README.md). ``verified_rows`` keeps every other check of
``rows`` unchanged (verified load, content address, provenance manifest, exact normalised-duplicate check, size bound) and
only omits that audit, so a paid GPU job never spends seconds re-deriving a result bound to an unchanged input.
``CachedTokenizer`` memoises encode/decode/token_bytes by their exact inputs: same outputs, computed once per document
instead of once per epoch. Nothing here reads the test split.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from rina.data.deduplication.dedup import normalized_key
from rina.data.learning.packing import pack
from rina.data.snapshots import load_snapshot

NEAR_DUPLICATE_AUDIT = (
    "not repeated: bound to the unchanged snapshot id; measured twice, 0 pairs >= 0.8 spanning splits "
    "(research/f3/corpus-20261203/frozen/README.md)"
)


PROBE_DOCS_PER_DOMAIN = 4


def identity(value) -> str:
    """Same function as ``rina.training.engine.identity`` (kept here so the data gates need no torch)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def probe_documents(train_docs, seed):
    """Fixed stratified TRAIN probe: the PROBE_DOCS_PER_DOMAIN documents of every domain with the smallest hash."""
    chosen = []
    for domain in sorted({d["domain"] for d in train_docs}):
        pool = [d for d in train_docs if d["domain"] == domain]
        chosen += sorted(pool, key=lambda r: identity([seed, r["document_id"]]))[:PROBE_DOCS_PER_DOMAIN]
    return chosen


def _sha(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def verified_rows(snapshot, split):
    """Same contract and checks as ``packing.rows`` except the quadratic near-duplicate audit (see module docstring)."""
    if split not in {"train", "validation"}:
        raise ValueError("F3-A reads only the train and validation splits; the test split is never loaded here")
    all_rows = load_snapshot(snapshot).to_pylist()
    manifest = json.loads((Path(snapshot) / "manifest.json").read_text())
    ordered = sorted(all_rows, key=lambda r: r["document_id"])
    content = {
        "schema_version": manifest["schema_version"],
        "config": manifest["filtering_and_split_config"],
        "documents": [[r["document_id"], r["curated_sha256"], r["split"], r["family_id"]] for r in ordered],
    }
    if _sha(content) != Path(snapshot).name:
        raise ValueError("snapshot content-address mismatch")
    if _sha([{k: v for k, v in r.items() if k != "text"} for r in ordered]) != manifest["source_manifest_sha256"]:
        raise ValueError("snapshot provenance manifest mismatch")
    if len(all_rows) > 5000:
        raise ValueError("reference loader is bounded to 5000 documents")
    exact = {}
    for r in all_rows:
        key = normalized_key(r["text"])
        if key in exact and exact[key] != r["split"]:
            raise ValueError("normalized duplicate spans frozen splits")
        exact[key] = r["split"]
    return [r for r in ordered if r["split"] == split]


class CachedTokenizer:
    """Drop-in for ``Tokenizer`` inside ``pack``: identical results, each distinct input computed once."""

    def __init__(self, tokenizer):
        self._tok = tokenizer
        self.sp = tokenizer.sp
        self.pad_id = tokenizer.pad_id
        self.manifest = tokenizer.manifest
        self._encoded, self._decoded, self._bytes = {}, {}, {}

    def encode(self, text):
        if text not in self._encoded:
            self._encoded[text] = self._tok.encode(text)
        return self._encoded[text]

    def decode(self, ids):
        key = tuple(ids)
        if key not in self._decoded:
            self._decoded[key] = self._tok.decode(ids)
        return self._decoded[key]

    def token_bytes(self, text):
        if text not in self._bytes:
            self._bytes[text] = self._tok.token_bytes(text)
        return self._bytes[text]


def domain_map(documents) -> dict[str, str]:
    """source_id -> domain; a source must have exactly one domain (otherwise per-domain attribution is ambiguous)."""
    out: dict[str, str] = {}
    for d in documents:
        if out.setdefault(d["source_id"], d["domain"]) != d["domain"]:
            raise ValueError(f"source {d['source_id']} has more than one domain")
    return out


def row_targets(packed, tokenizer, documents_by_id, domains):
    """Per-row supervised targets attributed to domains: (positions [T-1] domain name or None, bytes per domain).

    A target at token index t+1 is supervised iff valid[t] and valid[t+1] and not reset[t+1] (``target_mask``); it belongs
    to the document span that contains index t+1. Target bytes follow ``pack``: for a span starting at token offset
    ``o`` with ``take`` tokens, the bytes of tokens o+1 .. o+take-1.
    """
    span_of = [None] * len(packed.ids)
    byte_by_domain: Counter = Counter()
    for span in packed.provenance:
        domain = domains[span["source_id"]]
        for t in range(span["start"], span["end"]):
            span_of[t] = domain
        sizes = tokenizer.token_bytes(documents_by_id[span["document_id"]]["text"])
        offset, take = span["token_offset"], span["end"] - span["start"]
        byte_by_domain[domain] += sum(sizes[offset + 1 : offset + take])
    positions = [
        span_of[t + 1] if packed.valid[t] and packed.valid[t + 1] and not packed.reset[t + 1] else None
        for t in range(len(packed.ids) - 1)
    ]
    return positions, byte_by_domain


def packing_digest(packed_rows) -> str:
    return _sha([[p.ids, p.valid, p.reset, p.target_bytes] for p in packed_rows])


def simulate_updates(documents, tokenizer, seq, seed, batch_size, max_steps, domains):
    """Exact exposure accounting of the training loop WITHOUT a model: the same epoch packing, cursor and batch slicing as
    ``f3a.run_f3a_arm`` (an epoch ends with a partial batch; a batch with no supervised target is skipped without an update)."""
    by_id = {d["document_id"]: d for d in documents}
    step = epoch = supervised = processed_valid = padding = rows_seen = 0
    per_domain: Counter = Counter()
    per_epoch, unique_per_epoch = [], None
    while step < max_steps:
        packed = list(pack(documents, tokenizer, seq, seed, epoch))
        epoch_supervised = sum(p.supervised_tokens for p in packed)
        if unique_per_epoch is None:
            unique_per_epoch = epoch_supervised
        elif epoch_supervised != unique_per_epoch:
            raise ValueError("supervised positions per epoch changed between epochs")
        cursor, epoch_steps, epoch_sup = 0, 0, 0
        while cursor < len(packed) and step < max_steps:
            batch = packed[cursor : cursor + batch_size]
            n = sum(p.supervised_tokens for p in batch)
            cursor += len(batch)
            if n == 0:
                continue
            step += 1
            epoch_steps += 1
            supervised += n
            epoch_sup += n
            rows_seen += len(batch)
            for p in batch:
                processed_valid += sum(p.valid)
                padding += len(p.ids) - sum(p.valid)
                positions, _ = row_targets(p, tokenizer, by_id, domains)
                per_domain.update(x for x in positions if x is not None)
        per_epoch.append(
            {
                "epoch": epoch,
                "rows": len(packed),
                "updates": epoch_steps,
                "supervised": epoch_sup,
                "complete": cursor >= len(packed),
                "digest": packing_digest(packed),
            }
        )
        epoch += 1
    return {
        "seed": seed,
        "updates": step,
        "supervised_target_exposures": supervised,
        "unique_supervised_positions_per_epoch": unique_per_epoch,
        "unique_supervised_exposures": min(supervised, unique_per_epoch),
        "repeated_supervised_exposures": max(0, supervised - unique_per_epoch),
        "passes_over_training_data": supervised / unique_per_epoch,
        "rows_processed": rows_seen,
        "valid_tokens_processed": processed_valid,
        "padding_tokens_processed": padding,
        "supervised_by_domain": dict(sorted(per_domain.items())),
        "epochs": per_epoch,
    }
