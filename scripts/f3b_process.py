# ruff: noqa: E501
"""F3-B candidate processing into a NEW content-addressed evidence directory (never ``research/f3/corpus-20261203``, the hash-pinned F3-A evidence).

Streaming ``rina.data.scale.process`` steps (quality, duplicates, families, splits, leakage) for the NEW candidates, then the fixed-reference rule
against the restored F3-A corpus (``scripts/f3_hf.py pull``): historical documents keep their F3-A split and are never moved; a new document that is
a duplicate of, or shares material specific 13-grams across the train/held-out boundary with, ANY historical document is excluded from the pool;
a new document in a historical held-out family is excluded. Metadata only; approves nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from rina.data.deduplication.dedup import normalized_key
from rina.data.scale.common import log
from rina.data.scale.leakage import BOILER_DF, MATERIAL_SPECIFIC, DocGrams
from rina.data.scale.process import doc_id, gram_hashes, process, text_path, to_record
from rina.data.scale.report import summarize

PINNED = Path("research/f3/corpus-20261203")  # F3-A evidence: read-only for this script
EVIDENCE_ROOT = Path("research/f3b")
HIST_DIR = Path("data/f3/hf/data")
NEAR_DUP_CONTAINMENT = 0.8  # share of a new document's 13-grams found in one historical document => duplicate of it


def load_historical(hist_dir: Path, records: Path = PINNED / "records.jsonl") -> list[dict]:
    """F3-A documents (text + split + family) from the restored private copy; the pinned records must agree on every split."""
    ref = {}
    for line in records.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        ref[r["document_id"]] = r
    docs = [json.loads(x) for f in sorted(hist_dir.glob("*.jsonl")) for x in f.read_text(encoding="utf-8").splitlines()]
    if not docs:
        raise FileNotFoundError(f"no historical documents under {hist_dir}; run scripts/f3_hf.py pull")
    for d in docs:
        if ref[d["document_id"]]["split"] != d["split"] or ref[d["document_id"]]["family_id"] != d["family_id"]:
            raise ValueError(f"historical split/family mismatch: {d['document_id']}")
    return docs


def apply_fixed_reference(rows: list[dict], texts: dict[str, str], hist: list[dict], work: Path) -> dict:
    """Mutates ``rows``: new documents that break the fixed-reference rule lose review eligibility and their split. Returns evidence stats."""
    h_ids = {d["document_id"] for d in hist}
    h_sha = {d["extracted_sha256"] for d in hist} | {hashlib.sha256(d["text"].encode()).hexdigest() for d in hist}
    h_norm = {normalized_key(d["text"]): d["document_id"] for d in hist}
    h_fams = {d["family_id"]: d["split"] for d in hist if d["split"] in ("validation", "test")}
    store = DocGrams(work / "ref-leak.sqlite")
    split_of: dict[int, str] = {}
    hist_idx: set[int] = set()
    for d in sorted(hist, key=lambda x: x["document_id"]):
        i = store.add(d["document_id"], gram_hashes(d["text"]))
        split_of[i] = d["split"]
        hist_idx.add(i)
    new = [c for c in rows if c.get("review_eligible")]
    new_g = {doc_id(c): gram_hashes(texts[doc_id(c)]) for c in new}
    for c in new:
        i = store.add(doc_id(c), new_g[doc_id(c)])
        split_of[i] = c["provisional_split"] or "train"
    store.index()
    idx = {n: i for i, n in enumerate(store.names)}
    drop: dict[str, str] = {}
    for c in new:
        d = doc_id(c)
        t = texts[d]
        if d in h_ids or c["text_sha256"] in h_sha or normalized_key(t) in h_norm:
            drop[d] = "duplicate_of_historical_document"
        elif c.get("family_key") in h_fams or c.get("family_id") in h_fams:
            drop[d] = f"in_historical_{h_fams.get(c.get('family_key')) or h_fams.get(c.get('family_id'))}_family"
    stats: Counter[str] = Counter()
    for c in new:
        d = doc_id(c)
        g = new_g[d]
        if d in drop or not g:
            continue
        me, mine = idx[d], split_of[idx[d]]
        held = mine in ("validation", "test")
        hold = store.holders(g)
        per_hist: Counter[int] = Counter()
        specific = 0
        for ds in hold.values():
            others = ds - {me}
            for o in others & hist_idx:
                per_hist[o] += 1
            opp = {
                o for o in others if (split_of[o] == "train") == held
            }  # opposite side of the train/held-out boundary
            if opp and len(ds) < BOILER_DF:
                specific += 1
        if per_hist and per_hist.most_common(1)[0][1] / len(g) >= NEAR_DUP_CONTAINMENT:
            drop[d] = "near_duplicate_of_historical_document"
        elif specific / len(g) >= MATERIAL_SPECIFIC:
            drop[d] = "specific_13gram_leakage_across_split_boundary"
    store.db.close()
    (work / "ref-leak.sqlite").unlink(missing_ok=True)
    for c in rows:
        d = doc_id(c)
        if d in drop:
            c["rejection_reasons"] = [*c["rejection_reasons"], f"historical_reference:{drop[d]}"]
            c["review_eligible"], c["provisional_split"] = False, None
            stats[drop[d].split("_family")[0]] += 1
    return {
        "historical_documents": len(hist),
        "historical_splits": dict(Counter(d["split"] for d in hist)),
        "new_eligible_before": len(new),
        "excluded": dict(stats),
        "new_eligible_after": sum(1 for c in rows if c.get("review_eligible")),
        "new_after_by_split": dict(Counter(c["provisional_split"] for c in rows if c.get("review_eligible"))),
        "rule": "historical documents keep their F3-A split; new documents duplicate/leaking/family-linked to any historical document are excluded",
    }


def tree_sha(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in d.rglob("*") if x.is_file()):
        h.update(p.relative_to(d).as_posix().encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def output_dir(tag: str, root: Path = EVIDENCE_ROOT) -> Path:
    """New evidence directory ``research/f3b/processing-<tag>``; refuses an existing directory and anything under the F3-A evidence."""
    if not tag or "/" in tag or ".." in tag:
        raise ValueError("tag must be a plain name")
    out = root / f"processing-{tag}"
    if out.exists():
        raise FileExistsError(f"{out} exists; evidence is append-only, use a new tag")
    if PINNED in out.parents or out == PINNED:
        raise PermissionError("the F3-A evidence directory is hash-pinned")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tag", required=True, help="label recorded in stats.json (the directory name is content-addressed)"
    )
    ap.add_argument("--work", default="data/f3")
    ap.add_argument("--hist", default=str(HIST_DIR))
    a = ap.parse_args()
    stage = output_dir(a.tag)
    hist = load_historical(Path(a.hist))  # fail before any work if the reference is absent
    rows, stats = process(Path(a.work), log)
    texts = {
        doc_id(c): text_path(Path(a.work), c).read_text(encoding="utf-8") for c in rows if c["stage"] == "acquired"
    }
    ref = apply_fixed_reference(rows, texts, hist, Path(a.work))
    rows.sort(key=lambda c: (c["source_id"], c["unit_id"]))
    stage.mkdir(parents=True)
    with (stage / "candidates-processed.jsonl").open("w", encoding="utf-8") as fh:
        for c in rows:
            fh.write(json.dumps(c, sort_keys=True, ensure_ascii=False) + "\n")
    with (stage / "records.jsonl").open("w", encoding="utf-8") as fh:
        for c in rows:
            if c["stage"] == "acquired":
                fh.write(to_record(c).model_dump_json() + "\n")
    summary = summarize(rows)
    summary["processing"] = stats
    summary["fixed_reference"] = ref
    summary["tag"] = a.tag
    (stage / "stats.json").write_text(json.dumps(summary, indent=1, sort_keys=True, ensure_ascii=False))
    final = stage.parent / f"processing-{tree_sha(stage)[:16]}"
    if final.exists():
        shutil.rmtree(stage)
    else:
        stage.rename(final)
    print(final)
    print(json.dumps(ref, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
