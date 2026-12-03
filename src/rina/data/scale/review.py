"""Consolidated, stratified human-review packets and decision import (ADR-0006 steps 3, 5, 6). Records NO decisions itself.

A packet is a deterministic function of (candidate metadata, seed). Decisions are only ever imported from a file the human
exported; reviewer names and signatures are never invented here.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from rina.data.acquisition.govinfo import allocate
from rina.data.provenance.family_rule import parse_decisions, sample_gate
from rina.data.quality.checks import ReviewDecision
from rina.data.scale.common import now_utc, rank

SEED = 20261203
REVIEW_TOTAL, REVIEW_FLOOR = 50, 2  # ADR-0006 default N=50 per family (a judgement, not a derived number)
REJECT_CLASSES = ("rights", "authorship", "quality", "other")
BASE_CHECKLIST = {
    "license_verified_at_source": "The license/rights statement shown opens at the source URL and matches the recorded license_id",
    "authorship_evidence": "Named human author(s) and publication date are supported by the recorded evidence (pre-generative-AI)",
    "no_third_party_material": "No third-party copyrighted/permissioned material inside THIS document (figures, quotations, code)",
    "attribution_recorded": "The required attribution string is complete and correct",
    "no_personal_data": "No personal data beyond named authors/public officials in their public roles",
    "language_en": "English prose or technical English",
    "not_synthetic": "No sign of machine-generated text",
    "extraction_faithful": "Extracted text matches the source rendering (no loss or garbling)",
}
EXTRA_CHECK = {
    "pmc-oa-cloud": {"article_license_statement": "The article's own license statement is CC BY or CC0 (not only the dataset label)"},
    "cpython-docs-v3-10-0": {"psf_license_and_examples": "PSF License applies; no separately licensed code examples or third-party text"},
    "standard-ebooks-github": {"us_pd_basis": "First-publication year <= 1930 confirmed against an independent catalogue (US term); other jurisdictions noted"},
    "govinfo-bills-118-scale": {"us_gov_authorship": "Congressional document; no third-party copyrighted insert; not a private bill naming individuals"},
}  # fmt: skip


def stratum(c: dict) -> str:
    n = c.get("notes") or {}
    if c["source_id"] == "pmc-oa-cloud":
        return f"{n.get('article_type', '')}:{str(c['publication_date'])[:3]}"
    if c["source_id"] == "cpython-docs-v3-10-0":
        return n.get("stratum", "")
    if c["source_id"] == "govinfo-bills-118-scale":
        return n.get("measure_type", "")
    return "all"


def select_sample(
    cands: list[dict], source_id: str, total: int = REVIEW_TOTAL, floor: int = REVIEW_FLOOR
) -> list[dict]:
    pool = [c for c in cands if c["source_id"] == source_id and c.get("review_eligible")]
    strata: dict[str, list[dict]] = defaultdict(list)
    for c in pool:
        strata[stratum(c)].append(c)
    alloc = allocate(
        {k: len(v) for k, v in strata.items()}, min(total, len(pool)), min(floor, max(1, total // max(1, len(strata))))
    )
    return [
        c
        for k in sorted(strata)
        for c in sorted(strata[k], key=lambda c: rank(SEED, f"review:{c['source_id']}:{c['unit_id']}"))[: alloc[k]]
    ]  # fmt: skip


def packet_id(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def excerpt(text: str, head: int = 5000, mid: int = 2500, tail: int = 2500) -> str:
    if len(text) <= head + mid + tail + 200:
        return text
    m = len(text) // 2
    return f"{text[:head]}\n\n[... {m - head - mid // 2} chars omitted ...]\n\n{text[m - mid // 2 : m + mid // 2]}\n\n[... omitted ...]\n\n{text[-tail:]}"


def packet_docs(sample: list[dict], text_of) -> list[dict]:
    out = []
    for c in sample:
        text = text_of(c)
        if hashlib.sha256(text.encode()).hexdigest() != c["text_sha256"]:
            raise SystemExit(f"{c['unit_id']}: extracted text hash mismatch; refusing to build the packet")
        out.append(
            {
                "id": f"{c['source_id']}--{c['unit_id']}", "pkg": c["title"][:140], "url": c["canonical_url"], "official": c["canonical_url"],
                "raw": next(iter(c["raw"].values()), ""), "ext": c["text_sha256"], "retrieved": c["retrieval_date"],
                "sponsor": f"author: {c['author']} | license: {c['license_id']} | published: {c['publication_date']} | attribution: {c['attribution']}"
                + " | rights: " + " ; ".join(c["rights_evidence"])[:700] + " | authorship: " + " ; ".join(c["authorship_evidence"])[:500],
                "problems": c["rejection_reasons"], "flags": c["quality_flags"],
                "metrics": {"chars": c["text_chars"], "words": c["words"], "train_13gram_overlap": c.get("train_13gram_overlap", 0.0)},
                "text": excerpt(text),
            }
        )  # fmt: skip
    return out


def import_decisions(
    export: dict, sample_ids: list[str], reviewer: str, checklist: dict, decisions_path: Path
) -> list[str]:
    """Validate a human-exported decision file. Returns errors (empty = appended). All-or-nothing; invents nothing."""
    errs: list[str] = []
    rv = (export.get("reviewer") or "").strip()
    if not rv or rv != reviewer.strip():
        errs.append(f"reviewer in file ({rv!r}) must equal --reviewer ({reviewer!r})")
    if export.get("packet") != packet_id(sample_ids):
        errs.append("file was exported from a different packet")
    ids = set(sample_ids)
    done = {d.document_id for d in parse_decisions(decisions_path.read_bytes())} if decisions_path.exists() else set()
    new: list[ReviewDecision] = []
    for e in export.get("decisions", []):
        d, dec = e.get("document_id"), e.get("decision")
        if d not in ids:
            errs.append(f"{d}: not in the review sample")
            continue
        if dec is None or d in done:
            continue
        ticks, note = e.get("checklist", {}), (e.get("note") or "").strip()
        if dec == "approve":
            if not all(ticks.get(k) is True for k in checklist):
                errs.append(f"{d}: approve requires every checklist item ticked")
                continue
            reason = "checklist confirmed item by item" + (f"; {note}" if note else "")
        elif dec == "reject":
            if e.get("reject_class") not in REJECT_CLASSES or not note:
                errs.append(f"{d}: reject requires a class {REJECT_CLASSES} and a note")
                continue
            reason = f"[{e['reject_class']}] {note}"
        else:
            errs.append(f"{d}: decision must be approve, reject or null")
            continue
        ev = [f"checklist:{k}={str(bool(ticks.get(k))).lower()}" for k in checklist] + [
            f"packet:{export.get('packet')}"
        ]
        new.append(
            ReviewDecision(
                document_id=d,
                decision=dec,
                reviewer=rv,
                reason=reason,
                evidence=ev,
                decided_at=e.get("decided_at") or now_utc(),
            )
        )
    if errs:
        return errs
    decisions_path.parent.mkdir(parents=True, exist_ok=True)
    with decisions_path.open("a", encoding="utf-8") as fh:
        for n in new:
            fh.write(n.model_dump_json() + "\n")
    return []


def gate_status(sample_ids: list[str], decisions_path: Path) -> dict:
    decisions = parse_decisions(decisions_path.read_bytes()) if decisions_path.exists() else []
    return sample_gate(sample_ids, decisions)


def checklist_for(source_id: str) -> dict:
    return {**BASE_CHECKLIST, **EXTRA_CHECK.get(source_id, {})}


def write_sample(path: Path, sample: list[dict]) -> str:
    ids = [f"{c['source_id']}--{c['unit_id']}" for c in sample]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"document_id": i, "decision": None}) + "\n" for i in ids), encoding="utf-8")
    return packet_id(ids)


def consolidated_docs(sample: list[dict], text_of, family_sizes: dict[str, int]) -> list[dict]:
    """One entry per sampled document for the single consolidated interface: per-document evidence only, no decision."""
    base = {d["id"]: d for d in packet_docs(sample, text_of)}
    out = []
    for c in sample:
        did = f"{c['source_id']}--{c['unit_id']}"
        b = base[did]
        out.append(
            {
                "id": did, "source": c["source_id"], "label": c["title"][:60].replace("BILLS-", ""), "title": c["title"][:200],
                "author": c["author"], "license": c["license_id"], "published": c["publication_date"], "revision": c["revision"],
                "attribution": c["attribution"], "url": c["canonical_url"], "retrieved": c["retrieval_date"],
                "raw": b["raw"], "ext": c["text_sha256"], "family": c["family_id"], "family_size": family_sizes.get(c["family_id"], 1),
                "split": c.get("provisional_split"),
                "leak": f"total {c.get('train_13gram_overlap', 0.0):.3f}; boilerplate {c.get('train_13gram_overlap_boilerplate', 0.0):.3f}; specific {c.get('train_13gram_overlap_specific', 0.0):.3f}",
                "rights": c["rights_evidence"], "authorship": c["authorship_evidence"],
                "problems": c["rejection_reasons"], "flags": c["quality_flags"], "metrics": b["metrics"], "text": b["text"],
            }
        )  # fmt: skip
    return out


def split_consolidated(export: dict, sources: tuple[str, ...]) -> dict[str, dict]:
    """Turn one consolidated export into per-source exports for ``import_decisions`` (which validates each one)."""
    if export.get("interface") != "f3-consolidated-v1":
        raise ValueError("not a consolidated F3 export")
    out = {}
    for src in sources:
        out[src] = {
            "packet": (export.get("packets") or {}).get(src),
            "reviewer": export.get("reviewer"),
            "decisions": [d for d in export.get("decisions", []) if d.get("source_id") == src],
        }
    return out
