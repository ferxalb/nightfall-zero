"""Streaming candidate processing: quality, exact/normalised/near duplicates, families, provisional splits, leakage.

Every function reads documents one at a time from content-addressed files. The result is *metadata only* (no text) and
never approves anything: ``review_eligible`` means "no automatic problem found; a human may now look".
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from rina.data.deduplication.dedup import build_families, normalize_for_dedup, normalized_key, shingles
from rina.data.provenance import ApprovalStatus, DocumentRecord, QualityStatus, Split
from rina.data.quality.checks import QualityConfig, assess
from rina.data.scale.common import rank
from rina.data.scale.leakage import BOILER_DF, MATERIAL_SPECIFIC, analyze
from rina.data.scale.neardup import LSHConfig, NearDupIndex

NEAR_DUP_THRESHOLD = 0.8  # exclusion: a later near-duplicate is not review-eligible
FAMILY_JACCARD = 0.25  # grouping: companion/related documents share a split (13-gram containment ~ 0.4 at J ~ 0.25)
SPLIT_SHARES = (
    0.07,
    0.07,
)  # target validation / test share of each source's review-eligible *characters* (a convention)
SEED = 20261203
MAX_LEAK_ROUNDS = 4


def near_pairs_of(pairs: set[tuple[str, str]], d: str) -> list[str]:
    return [b if a == d else a for a, b in pairs if d in (a, b)]


def load_candidates(work_root: Path) -> list[dict]:
    rows: list[dict] = []
    for p in sorted(Path(work_root).glob("*/candidates.jsonl")):
        with p.open(encoding="utf-8") as fh:
            rows += [json.loads(x) for x in fh if x.strip()]
    return rows


def text_path(work_root: Path, c: dict) -> Path:
    return Path(work_root) / c["source_id"] / "extracted" / f"{c['text_sha256']}.txt"


def doc_id(c: dict) -> str:
    return f"{c['source_id']}:{c['unit_id']}"


def gram_hashes(text: str, n: int = 13) -> set[int]:
    w = normalize_for_dedup(text).split()
    return {
        int.from_bytes(hashlib.blake2b(" ".join(w[i : i + n]).encode(), digest_size=8).digest(), "big") - (1 << 63)
        for i in range(max(0, len(w) - n + 1))
    }


class GramStore:
    """Disk-backed set of 64-bit n-gram hashes (sqlite): bounded memory for any corpus size."""

    def __init__(self, path: Path) -> None:
        Path(path).unlink(missing_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE g (h INTEGER PRIMARY KEY)")

    def add(self, hashes: set[int]) -> None:
        self.db.executemany("INSERT OR IGNORE INTO g VALUES (?)", ((h,) for h in hashes))

    def count_present(self, hashes: set[int]) -> int:
        hs, n = list(hashes), 0
        for i in range(0, len(hs), 900):  # stay below SQLite's historical 999-variable limit
            chunk = hs[i : i + 900]
            sql = "SELECT COUNT(*) FROM g WHERE h IN (" + ",".join("?" * len(chunk)) + ")"  # noqa: S608 - placeholders only
            n += self.db.execute(sql, chunk).fetchone()[0]
        return n


def assign_provisional_splits(rows: list[dict], eligible: set[str]) -> dict[str, str]:
    """Source-aware, family-aware greedy split by character share. Deterministic given (rows, SEED)."""
    by_source: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for c in rows:
        if doc_id(c) in eligible:
            by_source[c["source_id"]][c["family_id"]].append(c)
    split: dict[str, str] = {}
    for fams in by_source.values():
        total = sum(c["text_chars"] for f in fams.values() for c in f)
        need = {"validation": SPLIT_SHARES[0] * total, "test": SPLIT_SHARES[1] * total}
        have = {"validation": 0, "test": 0}
        for fam in sorted(fams, key=lambda f: rank(SEED, f"split:{f}")):
            size = sum(c["text_chars"] for c in fams[fam])
            tgt = next(
                (s for s in ("validation", "test") if have[s] < need[s] and have[s] + size <= 1.6 * need[s] + 1),
                "train",
            )
            if tgt != "train":
                have[tgt] += size
            for c in fams[fam]:
                split[doc_id(c)] = tgt
    return split


def process(work_root: Path, log=lambda m: None) -> tuple[list[dict], dict]:
    rows = load_candidates(work_root)
    acquired = [c for c in rows if c["stage"] == "acquired"]
    qcfg = QualityConfig()
    idx = NearDupIndex(LSHConfig(), NEAR_DUP_THRESHOLD)
    fam_idx = NearDupIndex(LSHConfig(num_perm=128, bands=64), FAMILY_JACCARD)  # same signature, 64 bands x 2 rows
    seen_text: dict[str, str] = {}
    seen_norm: dict[str, str] = {}
    by_id = {doc_id(c): c for c in rows}
    for n, c in enumerate(sorted(acquired, key=doc_id), 1):
        d = doc_id(c)
        text = text_path(work_root, c).read_text(encoding="utf-8")
        q = assess(text, max(c["raw_bytes"], 1), qcfg)
        c["quality_failures"], c["quality_flags"] = list(q.failures), list(q.flags)
        c["utf8_bytes"] = len(text.encode("utf-8"))
        c["words"] = len(text.split())
        dup = seen_text.setdefault(c["text_sha256"], d)
        nd = seen_norm.setdefault(normalized_key(text), d)
        c["exact_duplicate_of"] = dup if dup != d else None
        c["normalized_duplicate_of"] = nd if nd != d and dup == d else None
        sig = idx.hasher.signature(shingles(text))
        idx.add_signature(d, sig)
        fam_idx.add_signature(d, sig)
        if n % 200 == 0:
            log(f"processed {n}/{len(acquired)}")
    load = lambda d: shingles(text_path(work_root, by_id[d]).read_text(encoding="utf-8"))  # noqa: E731
    pairs, ncand = idx.pairs(load)
    fam_pairs, fam_ncand = fam_idx.pairs(load)
    ids = sorted(doc_id(c) for c in acquired)
    manual = {doc_id(c): c["family_key"] for c in acquired}
    near_members = {x for p in pairs for x in p}
    reasons: Counter[str] = Counter()
    eligible: set[str] = set()
    for c in rows:
        d = doc_id(c)
        why = list(c["problems"])
        if c["stage"] == "acquired":
            why += [f"quality:{x.split('(')[0]}" for x in c["quality_failures"]]
            if c["exact_duplicate_of"]:
                why.append("exact_duplicate")
            if c["normalized_duplicate_of"]:
                why.append("normalized_duplicate")
            if any(x < d for x in near_pairs_of(pairs, d)):
                why.append("near_duplicate_of_earlier_document")
        c["rejection_reasons"] = why
        c["review_eligible"] = c["stage"] == "acquired" and not why
        for w in why:
            reasons[(c["source_id"], w.split("(")[0])] += 1
        if c["review_eligible"]:
            eligible.add(d)
    grams = {
        doc_id(c): gram_hashes(text_path(work_root, c).read_text(encoding="utf-8"))
        for c in acquired
        if doc_id(c) in eligible
    }
    links: set[tuple[str, str]] = set()
    rounds: list[dict] = []
    for rnd in range(MAX_LEAK_ROUNDS + 1):
        fam = build_families(ids, fam_pairs | pairs | links, manual)
        for c in acquired:
            d = doc_id(c)
            c["family_id"] = fam[d]
            c["near_duplicate_pairs"] = sorted(b if a == d else a for a, b in pairs if d in (a, b))
            c["near_duplicate_of_earlier"] = [x for x in c["near_duplicate_pairs"] if x < d]
        split = assign_provisional_splits(acquired, eligible)
        for c in acquired:
            c["provisional_split"] = split.get(doc_id(c))
        leak = analyze(
            [(d, split[d], g) for d, g in sorted(grams.items())], Path(work_root) / "leak.sqlite", log
        )  # 13-gram sharing of validation/test documents with train, boilerplate vs specific
        material = [r for r in leak if r["material"]]
        rounds.append({"round": rnd, "material_documents": len(material), "linked_pairs": len(links)})
        log(f"leakage round {rnd}: {len(material)} material")
        if not material:
            break
        for r in material:  # force the held-out document and its top train neighbour into one family
            if r["top_specific_train_docs"]:
                links.add(tuple(sorted((r["document_id"], r["top_specific_train_docs"][0][0]))))
    by_doc = {r["document_id"]: r for r in leak}
    for c in acquired:
        r = by_doc.get(doc_id(c))
        c["train_13gram_overlap"] = r["overlap_total"] if r else 0.0
        c["train_13gram_overlap_boilerplate"] = r["overlap_boilerplate"] if r else 0.0
        c["train_13gram_overlap_specific"] = r["overlap_specific"] if r else 0.0
    flagged = [r for r in leak if r["overlap_total"] > 0.05]
    stats = {
        "near_duplicate": {
            "threshold": NEAR_DUP_THRESHOLD,
            "lsh": [LSHConfig().num_perm, LSHConfig().bands],
            "candidate_pairs_verified": ncand,
            "verified_pairs": len(pairs),
            "documents_in_pairs": len(near_members),
            "oversize_buckets_skipped": idx.oversize_buckets,
        },  # fmt: skip
        "rejection_reasons": {f"{s}|{r}": n for (s, r), n in sorted(reasons.items())},
        "leakage": {
            "boilerplate_df_threshold": BOILER_DF,
            "material_specific_threshold": MATERIAL_SPECIFIC,
            "rounds": rounds,
            "family_links_added": sorted(map(list, links)),
            "heldout_documents": len(leak),
            "over_5pct_total_overlap": len(flagged),
            "over_5pct_all_boilerplate_dominated": sum(r["overlap_specific"] < MATERIAL_SPECIFIC for r in flagged),
            "max_total_overlap": max((r["overlap_total"] for r in leak), default=0.0),
            "max_specific_overlap": max((r["overlap_specific"] for r in leak), default=0.0),
            "per_document": [r for r in leak if r["overlap_total"] > 0.05],
        },  # fmt: skip
        "benchmark_contamination": "not_run: no evaluation reference sets exist (never fabricated)",
        "family_grouping": {
            "jaccard_threshold": FAMILY_JACCARD,
            "candidate_pairs_verified": fam_ncand,
            "verified_pairs": len(fam_pairs),
            "family_size_distribution": dict(
                sorted(Counter(Counter(c["family_id"] for c in acquired).values()).items())
            ),
        },  # fmt: skip
        "families": len({c["family_id"] for c in acquired}),
    }
    return rows, stats


def to_record(c: dict) -> DocumentRecord:
    """Schema-v2 record. Never approved: quarantined (any problem) or pending_review (eligible for a human)."""
    raw = next(iter(c["raw"].values()), "0" * 64)
    quarantined = not c["review_eligible"]
    return DocumentRecord(
        document_id=doc_id(c).replace(":", "--"),
        source_id=c["source_id"],
        canonical_url=c["canonical_url"],
        publication_date=c["publication_date"],
        retrieval_date=c["retrieval_date"] or "unknown",
        author=c["author"],
        revision=c["revision"],
        license_id=c["license_id"],
        rights_evidence=[*c["rights_evidence"], f"attribution:{c['attribution']}"],
        authorship_evidence=c["authorship_evidence"],
        raw_sha256=raw,
        extracted_sha256=c["text_sha256"],
        extraction_version=c["extraction_version"],
        language=c["language"],
        domain=c["domain"],
        quality_status=QualityStatus.FAILED if c.get("quality_failures") else QualityStatus.NEEDS_HUMAN_REVIEW,
        approval_status=ApprovalStatus.QUARANTINED if quarantined else ApprovalStatus.PENDING_REVIEW,
        family_id=c.get("family_id"),
        split=Split(c["provisional_split"]) if c.get("provisional_split") else Split.UNASSIGNED,
    )
