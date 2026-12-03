"""Deterministic, bounded-context packing; no recurrent state crosses a row.

Long documents overlap one token at row boundaries so every within-document
next-token target appears exactly once. No BOS/EOS or generated text is added.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from rina.data.deduplication.dedup import brute_force_pairs, normalized_key, shingles

from rina.data.snapshots import load_snapshot


def rows(snapshot, split):
    if split not in {"train", "validation", "test"}:
        raise ValueError("explicit frozen split required")
    all_rows = load_snapshot(snapshot).to_pylist()
    manifest = json.loads((Path(snapshot) / "manifest.json").read_text())
    ordered = sorted(all_rows, key=lambda r: r["document_id"])
    def sha(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                         ensure_ascii=True).encode()).hexdigest()
    content = {"schema_version": manifest["schema_version"],
               "config": manifest["filtering_and_split_config"],
               "documents": [[r["document_id"], r["curated_sha256"], r["split"], r["family_id"]]
                             for r in ordered]}
    if sha(content) != Path(snapshot).name:
        raise ValueError("snapshot content-address mismatch")
    if sha([{k: v for k, v in r.items() if k != "text"} for r in ordered]) != manifest["source_manifest_sha256"]:
        raise ValueError("snapshot provenance manifest mismatch")
    # F2 first-run implementation deliberately bounded; larger corpora need an audited scalable scan.
    if len(all_rows) > 5000:
        raise ValueError("F2 reference loader is bounded to 5000 documents")
    splits = {r["document_id"]: r["split"] for r in all_rows}
    exact = {}
    for r in all_rows:
        key = normalized_key(r["text"])
        if key in exact and exact[key] != r["split"]:
            raise ValueError("normalized duplicate spans frozen splits")
        exact[key] = r["split"]
    pairs = brute_force_pairs({r["document_id"]: shingles(r["text"]) for r in all_rows}, 0.8)
    if any(splits[a] != splits[b] for a, b in pairs):
        raise ValueError("near duplicate spans frozen splits")
    return [r for r in ordered if r["split"] == split]


@dataclass
class Packed:
    ids: list[int]
    valid: list[bool]
    reset: list[bool]
    provenance: list[dict]
    # UTF-8 bytes attributed to supervised targets (not initial/reset tokens).
    target_bytes: int

    @property
    def supervised_tokens(self):
        return sum(self.valid[t] and self.valid[t + 1] and not self.reset[t + 1]
                   for t in range(len(self.ids) - 1))


def pack(documents, tokenizer, length=512, seed=0, epoch=0):
    if length < 2:
        raise ValueError("length must be >=2")
    ordered = sorted(documents, key=lambda r: hashlib.sha256(
        f"{seed}:{epoch}:{r['document_id']}".encode()).digest())
    ids, resets, provenance, nbytes = [], [], [], 0

    def result():
        n = len(ids)
        return Packed(ids + [tokenizer.pad_id] * (length - n), [True] * n + [False] * (length - n),
                      resets + [False] * (length - n), list(provenance), nbytes)

    for doc in ordered:
        tokens = tokenizer.encode(doc["text"])
        if tokenizer.decode(tokens) != doc["text"]:
            raise ValueError(f"non-exact tokenizer round trip: {doc['document_id']}")
        # Byte attribution from immutable SentencePiece offsets, not decoded individual pieces.
        sizes = tokenizer.token_bytes(doc["text"])
        if sum(sizes) != len(doc["text"].encode("utf-8")):
            raise ValueError("token byte surfaces do not partition original UTF-8 text")
        if tokenizer.sp.unk_id() in tokens or tokenizer.pad_id in tokens:
            raise ValueError("unknown/pad token in document")
        if len(sizes) != len(tokens):
            raise ValueError("token byte alignment mismatch")
        pos = 0
        while pos < len(tokens):
            if len(ids) == length or length - len(ids) == 1 and len(tokens) - pos > 1:
                yield result()
                ids, resets, provenance, nbytes = [], [], [], 0
            take = min(length - len(ids), len(tokens) - pos)
            start = len(ids)
            ids.extend(tokens[pos:pos + take])
            resets.extend([True] + [False] * (take - 1))
            provenance.append({k: doc[k] for k in ("document_id", "source_id", "canonical_url",
                                                   "curated_sha256", "family_id", "split")}
                              | {"start": start, "end": len(ids), "token_offset": pos})
            nbytes += sum(sizes[pos + 1:pos + take])
            pos += take
            if pos < len(tokens):
                pos -= 1  # one context token, never a duplicate target
                yield result()
                ids, resets, provenance, nbytes = [], [], [], 0
    if ids:
        yield result()
