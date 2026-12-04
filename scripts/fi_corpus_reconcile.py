# ruff: noqa: E501
"""First-intelligence corpus reconciliation: the promoted HF release (2,483 documents) against frozen v1, canonical pipeline only.

Subcommands
  fetch            read-only downloads into gitignored ``data/f3/fi-reconcile`` (pinned HF commits, sha256-checked) and the original
                   bytes of the 21 curriculum source files at their pinned GitHub commits.
  reconcile        offline: canonical records (``scale.process.to_record``), ``admission_violations``, provenance, exact/near duplicates
                   against v1 (all splits) and within the batch, families, held-out preservation, 13-gram leakage, synthetic and rights
                   screens, splits, train tokens with the frozen v1 tokenizer, UNSIGNED rule/decision/approval drafts, predicted snapshot id.
  record-approval  OWNER ONLY. Records the owner's own statement as decisions, fills the four human-only rule fields and signs the
                   consolidated approval. This script never runs it on anyone's behalf.
  freeze           ``--dry-run`` prints the predicted v2 snapshot id. Without ``--dry-run`` it refuses unless the owner signed; then it
                   applies the signed rules (``apply_hetero_rule``), curates, and freezes v1 + approved batch with ``freeze_snapshot``.

Nothing here approves a document. Corpus text stays under ``data/`` (gitignored); files under ``research/`` carry metadata only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tarfile
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq

from rina.data.acquisition.sources import SourceRegistry
from rina.data.deduplication.dedup import build_families, normalized_key, shingles, split_leakage
from rina.data.provenance.family_rule import REASON_TAG, parse_decisions, sample_gate
from rina.data.provenance.hetero_rule import (
    ATTRIBUTION_PREFIX,
    COPYRIGHT_NOTICE_PREFIX,
    LICENSE_TEXT_PREFIX,
    NOTICE_REQUIRED,
    PLACEHOLDERS,
    SUPPORTED_LICENSES,
    HeteroFamilyRule,
    apply_hetero_rule,
    build_evidence_manifest,
    record_digest,
)
from rina.data.provenance.schema import SCHEMA_VERSION, SHA256_RE, DocumentRecord, admission_violations
from rina.data.quality.checks import QualityConfig, ReviewDecision, assess
from rina.data.scale.admission import PENDING, SOURCES
from rina.data.scale.common import pii_problems, rights_problems
from rina.data.scale.curate import curate_records, curate_text
from rina.data.scale.leakage import analyze
from rina.data.scale.neardup import LSHConfig, NearDupIndex
from rina.data.scale.process import (
    FAMILY_JACCARD,
    MAX_LEAK_ROUNDS,
    NEAR_DUP_THRESHOLD,
    assign_provisional_splits,
    gram_hashes,
    to_record,
)
from rina.data.scale.review import select_sample
from rina.data.snapshots import SnapshotConfig, freeze_snapshot, load_snapshot, verify_snapshot
from rina.data.snapshots.snapshot import _canon, _sha

HF = "https://huggingface.co"
REPO = "ferxalb/nightfall-zero-corpus"
COMMIT = "c97e4f47de8cf87f57230045d98dcb9d2551fb2d"
RELEASE = "releases/2026-12-04-promoted-49577067"
PARQUET_SHA = "4957706753cb566ce8daf2e50b1fb6d463067a09960501b3d4afa2ca94211a06"
QREPO = "ferxalb/nightfall-zero-f3b-quarantine"
QCOMMIT = "9d16a910653e25389c3c788d0124700d2b306e12"
EXPANSION = "expanded-review/2026-12-04-b2157679/corpus-review.parquet"
EXPANSION_SHA = "b21576790853ca6fa443903d388a34d5b9236a4f9a757439d235075595c873f4"
GOV_ARCHIVE_SHA = "14500bf86c37963ca0bf862569ec9f328f5d3ab16083f14eb8358408e58d849b"
V1 = "1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb"
TOKENIZER_SHA = "29302e67cef72d13d06eb02f5089d1a4627ec34bd748c6c64d7a5ceb2917bfd9"
GOV = "govinfo-bills-118-scale"
SIGNATURE_STAGE = {  # admission_violations entries that only the signed rule resolves (apply_hetero_rule sets these fields)
    "approval_status=pending_review", "quality_status=needs_human_review", "synthetic_status=unknown",
    "missing_review_evidence", "missing_reviewer", "missing_curated_sha256",
}  # fmt: skip
#: Generated-text / project-authorship markers (fail-closed: any hit quarantines; reviewed by a human, never auto-cleared).
GENERATED = re.compile(
    r"as an ai(?: language model)?\b|\bchatgpt\b|\bgpt-[34]\b|large language model|i'm sorry, but i|certainly! here|"
    r"generated (?:by|with) (?:an? )?(?:ai|llm|language model)",
    re.IGNORECASE,
)
PROJECT = re.compile(r"nightfall[ -]zero|\brina genesis\b|enosis labs|curriculum[_ ]objective", re.IGNORECASE)


@dataclass(frozen=True)
class Paths:
    work: Path = Path("data/f3/fi-reconcile")
    snapshots: Path = Path("data/f3/snapshots")
    tokenizer: Path = Path("data/f3/tokenizer-bpe8192")
    out: Path = Path("research/first-intelligence/corpus")
    v1_evidence: Path = Path("research/f3/corpus-20261203")
    registry: Path = Path("data/registry/sources.yaml")
    frames: Path = Path("research/f3b/frames")

    @property
    def release(self) -> Path:
        return self.work / "promoted" / RELEASE

    @property
    def gov_extracted(self) -> Path:
        return self.work / "qx" / "data" / "f3" / GOV / "extracted"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tsha(text: str) -> str:
    return sha256_hex(text.encode("utf-8"))


def digest_of(obj) -> str:
    return sha256_hex(_canon(obj))


# ------------------------------------------------------------------------------------------------------------------- fetch
def _get(url: str) -> bytes:
    token = os.environ.get("HF_TOKEN", "proxy-injected")
    headers = {"Authorization": f"Bearer {token}"} if url.startswith(HF) else {}
    req = urllib.request.Request(url, headers=headers)  # noqa: S310 - fixed https hosts only
    with urllib.request.urlopen(req, timeout=300) as r:  # noqa: S310
        return r.read()


def fetch(p: Paths, plan_rows: Iterable[dict] | None = None) -> dict:
    """Read-only GETs pinned by commit; every large artifact is sha256-checked before use."""
    files = [
        "release-manifest.json", "snapshot-manifest.json", "tokenizer-manifest.json",
        f"{RELEASE}/audit.json", f"{RELEASE}/candidate-plan.tsv", f"{RELEASE}/documents.parquet",
        *[f"candidates/review-{i:03d}.jsonl" for i in range(6)],
    ]  # fmt: skip
    for f in files:
        dest = p.work / "promoted" / f
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(_get(f"{HF}/datasets/{REPO}/resolve/{COMMIT}/{f}"))
    if sha256_hex((p.release / "documents.parquet").read_bytes()) != PARQUET_SHA:
        raise SystemExit("promoted documents.parquet sha256 mismatch")
    for f, want in ((EXPANSION, EXPANSION_SHA), (f"{GOV}.tar.xz", GOV_ARCHIVE_SHA)):
        dest = p.work / "quarantine-repo" / f
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(_get(f"{HF}/datasets/{QREPO}/resolve/{QCOMMIT}/{f}"))
        if sha256_hex(dest.read_bytes()) != want:
            raise SystemExit(f"{f}: sha256 mismatch")
    if not p.gov_extracted.exists():
        with tarfile.open(p.work / "quarantine-repo" / f"{GOV}.tar.xz") as tf:
            tf.extractall(p.work / "qx", filter="data")  # noqa: S202 - 'data' filter rejects absolute/parent paths and links
    originals = 0
    rows = plan_rows if plan_rows is not None else curriculum_rows(p)
    for d in (
        rows
    ):  # the 21 curriculum source files, original bytes at the pinned commit (proves the text is the source file)
        dest = p.work / "originals" / f"{d['raw_sha256']}.bin"
        if not dest.exists():
            data = _get(d["raw_url"])
            if sha256_hex(data) != d["raw_sha256"]:
                raise SystemExit(f"{d['raw_url']}: bytes differ from the recorded raw_sha256")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        originals += 1
    return {"release_files": len(files), "curriculum_originals": originals}


# ------------------------------------------------------------------------------------------------------------- loading
def load_plan(path: Path) -> dict[tuple[str, str], dict]:
    lines = [x.split("\t") for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    head = lines[0]
    return {(r[1], r[2]): dict(zip(head, r, strict=True)) for r in lines[1:]}


def candidate_of(row: Mapping) -> dict:
    """Candidate-stage dict (the shape ``scale.process.to_record`` consumes) from one promoted parquet row."""
    prov = json.loads(row["source_provenance_json"])
    c = {
        **prov,
        **{k: row[k] for k in ("source_id", "domain", "title", "canonical_url", "revision", "author", "license_id",
                               "attribution", "publication_date", "rights_evidence", "authorship_evidence")},
    }  # fmt: skip
    c["text_sha256"] = row["extracted_sha256"]
    c["language_tag"] = row["language"]
    # BCP-47 regional tags reduce to their primary subtag, as the Standard Ebooks adapter already does for v1 (sebooks.py: language="en").
    c["language"] = row["language"].split("-")[0].lower()
    c["notes"] = prov.get("notes") if isinstance(prov.get("notes"), dict) else {}
    return c


def record_id(c: Mapping) -> str:
    return f"{c['source_id']}:{c['unit_id']}".replace(":", "--")


def raw_digest(c: Mapping) -> str | None:
    vals = list((c.get("raw") or {}).values())
    return vals[0] if vals and isinstance(vals[0], str) and SHA256_RE.match(vals[0]) else None


def curriculum_rows(p: Paths) -> list[dict]:
    plan = load_plan(p.release / "candidate-plan.tsv")
    out = []
    for row in pq.read_table(
        p.release / "documents.parquet", columns=["source_id", "source_provenance_json"]
    ).to_pylist():
        c = json.loads(row["source_provenance_json"])
        if (row["source_id"], c["unit_id"]) in plan:
            url, sha = next(iter(c["raw"].items()))
            out.append({"raw_url": url, "raw_sha256": sha})
    return out


# ------------------------------------------------------------------------------------------------------------- checks
def rule_precheck(rec: DocumentRecord, spec: Mapping, extraction_version: str) -> str | None:
    """The signature-independent conditions of ``apply_hetero_rule`` in its order (the signed rule stays authoritative at freeze)."""
    ev = " | ".join(rec.rights_evidence + rec.authorship_evidence)
    if rec.license_id not in spec["allowed"] or rec.license_id not in SUPPORTED_LICENSES:
        return "license_not_allowed_by_rule"
    if rec.author.strip().lower() in PLACEHOLDERS:
        return "missing_author"
    if rec.license_id in NOTICE_REQUIRED and not (
        any(
            e.startswith(LICENSE_TEXT_PREFIX) and SHA256_RE.match(e[len(LICENSE_TEXT_PREFIX) :])
            for e in rec.rights_evidence
        )
        and any(
            e.startswith(COPYRIGHT_NOTICE_PREFIX) and e[len(COPYRIGHT_NOTICE_PREFIX) :].strip()
            for e in rec.rights_evidence
        )
    ):
        return "license_text_or_copyright_notice_missing"
    if not any(e.startswith(ATTRIBUTION_PREFIX) and e[len(ATTRIBUTION_PREFIX) :].strip() for e in rec.rights_evidence):
        return "missing_attribution"
    if not rec.authorship_evidence or not [e for e in rec.rights_evidence if not e.startswith(ATTRIBUTION_PREFIX)]:
        return "missing_rights_or_authorship_evidence"
    if any(m not in ev for m in spec["required"]):
        return "required_rights_marker_missing"
    if rec.domain != spec["domain"] or rec.language != "en":
        return "domain_or_language_mismatch"
    if rec.extraction_version != extraction_version:
        return "extraction_version_mismatch"
    return None


def pinned_blob_problem(c: Mapping, frames: Path) -> str | None:
    """Pinned-repo sources: the recorded git blob SHA-1 must be the committed frame's entry for that path at that commit."""
    f = frames / f"{c['source_id']}.json"
    if not f.exists():
        return None
    frame = json.loads(f.read_text(encoding="utf-8"))
    blob = {e["path"]: e["blob_sha1"] for e in frame["files"]}.get(c["unit_id"])
    ev = [e.split(":", 1)[1] for e in c["rights_evidence"] if e.startswith("git_blob_sha1:")]
    if blob is None or ev != [blob] or not c["revision"].endswith(f"@{frame['commit']}:{blob}"):
        return "pinned_blob_not_in_committed_frame"
    return None


def generated_hits(text: str, objectives: Iterable[str]) -> list[str]:
    out = []
    low = " ".join(text.lower().split())
    for o in objectives:
        if " ".join(o.lower().split()) in low:
            out.append("curriculum_objective_in_text")
    if GENERATED.search(text):
        out.append("possible_generated_text")
    if PROJECT.search(text):
        out.append("project_authored_text")
    return sorted(set(out))


def static_reasons(c: dict, text: str, extracted: str | None, ctx: Mapping) -> list[str]:
    """Per-document provenance, integrity, rights, quality, PII and synthetic screens (no cross-document information)."""
    why: list[str] = []
    sid = c["source_id"]
    if sid not in ctx["registered"]:
        why.append("unregistered_source")
    if sid not in SOURCES:
        why.append("no_admission_rule_spec")
    if c.get("document_id", record_id(c)) != record_id(c):
        why.append("document_id_not_canonical")
    if tsha(text) != c["curated_sha256"]:
        why.append("curated_text_hash_mismatch")
    if extracted is None:
        why.append("extracted_text_unavailable")
    elif tsha(extracted) != c["text_sha256"]:
        why.append("extracted_text_hash_mismatch")
    elif tsha(curate_text(extracted, sid)[0]) != c["curated_sha256"]:
        why.append("curation_not_reproducible")
    if raw_digest(c) is None:
        why.append("missing_raw_digest")
    if not str(c.get("revision") or "").strip() or c.get("revision") == "unknown":
        why.append("unknown_revision")
    if not str(c.get("canonical_url", "")).startswith("https://"):
        why.append("missing_canonical_url")
    blob = pinned_blob_problem(c, ctx["frames"])
    if blob:
        why.append(blob)
    if c["language"] != "en":
        why.append(f"language_not_english({c['language_tag']})")
    if c.get("problems"):
        why += [f"acquisition_problem:{x.split('(')[0]}" for x in c["problems"]]
    body = extracted if extracted is not None else text
    q = assess(body, max(int(c.get("raw_bytes") or 0), 1), QualityConfig())
    c["quality_failures"], c["quality_flags"] = list(q.failures), list(q.flags)
    why += [f"quality:{x.split('(')[0]}" for x in q.failures]
    screens = pii_problems(body) + ([] if sid == GOV else rights_problems(body))  # same detectors each adapter applies
    why += [x.split("(")[0] for x in screens]
    why += generated_hits(body, ctx["objectives"])
    return sorted(set(why))


# ------------------------------------------------------------------------------------------------------------- families/splits
def chain_pairs(groups: Mapping[str, list[str]]) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for members in groups.values():
        ms = sorted(set(members))
        out |= {(a, b) for a, b in zip(ms, ms[1:], strict=False)}
    return out


@dataclass
class SplitResult:
    split: dict[str, str]
    family: dict[str, str]
    conflicts: set[str] = field(default_factory=set)


def assign_splits(new: Mapping[str, dict], v1: Mapping[str, dict], pairs: set[tuple[str, str]]) -> SplitResult:
    """Families over v1 + new; a family holding v1 documents keeps their (single) split; new-only families use the canonical
    source- and family-aware rule (``assign_provisional_splits``). v1 assignments never change; conflicts are returned."""
    ids = sorted(set(new) | set(v1))
    known = set(ids)
    comp = build_families(ids, {q for q in pairs if q[0] in known and q[1] in known})
    members: dict[str, list[str]] = defaultdict(list)
    for d in ids:
        members[comp[d]].append(d)
    split: dict[str, str] = {d: v1[d]["split"] for d in v1}
    family: dict[str, str] = {d: v1[d]["family_id"] for d in v1}
    conflicts: set[str] = set()
    free: list[dict] = []
    for root, ms in members.items():
        old = [m for m in ms if m in v1]
        fresh = [m for m in ms if m in new]
        if not fresh:
            continue
        if old:
            splits = {v1[m]["split"] for m in old}
            if len(splits) > 1:
                conflicts |= set(fresh)
                continue
            for m in fresh:
                split[m], family[m] = v1[old[0]]["split"], min(v1[o]["family_id"] for o in old)
        else:
            fam = root.replace("--", ":", 1)
            for m in fresh:
                family[m] = fam
                free.append({**new[m], "family_id": fam})
    got = assign_provisional_splits(free, {f"{c['source_id']}:{c['unit_id']}" for c in free})
    by_fam: dict[str, set[str]] = defaultdict(set)
    for c in free:
        by_fam[c["family_id"]].add(got[f"{c['source_id']}:{c['unit_id']}"])
    for c in free:  # a family spanning sources gets one split (most protective: test > validation > train)
        s = by_fam[c["family_id"]]
        split[record_id(c)] = "test" if "test" in s else "validation" if "validation" in s else "train"
    return SplitResult(split, family, conflicts)


def minhash_pairs(texts: Mapping[str, str]) -> tuple[set, set, dict]:
    from rina.data.scale.audit import FastMinHasher

    cfg = LSHConfig()
    hasher = FastMinHasher(cfg)
    near, fam = NearDupIndex(cfg, NEAR_DUP_THRESHOLD), NearDupIndex(LSHConfig(num_perm=128, bands=64), FAMILY_JACCARD)
    for d in sorted(texts):
        sig = hasher.signature(shingles(texts[d]))
        near.add_signature(d, sig)
        fam.add_signature(d, sig)
    load = lambda d: shingles(texts[d])  # noqa: E731
    np_, n_c = near.pairs(load)
    fp, f_c = fam.pairs(load)
    stats = {"near_candidates_verified": n_c, "family_candidates_verified": f_c, "oversize_buckets": near.oversize_buckets + fam.oversize_buckets}  # fmt: skip
    return np_, fp, stats


# ------------------------------------------------------------------------------------------------------------- reconcile
def predicted_snapshot_id(rows: Iterable[tuple[str, str, str, str]], cfg: SnapshotConfig) -> str:
    """``freeze_snapshot``'s content address for (document_id, curated_sha256, split, family_id) rows; no files are written."""
    return _sha(
        _canon(
            {"schema_version": SCHEMA_VERSION, "config": cfg.to_json(), "documents": [list(r) for r in sorted(rows)]}
        )
    )


def count_tokens(texts: Mapping[str, str], tokenizer: Path) -> dict[str, int]:
    import sentencepiece as spm

    model = tokenizer / "tokenizer.model"
    if sha256_hex(model.read_bytes()) != TOKENIZER_SHA:
        raise SystemExit("tokenizer.model is not the frozen v1 tokenizer")
    sp = spm.SentencePieceProcessor(model_file=str(model))
    return {d: len(sp.encode(t, out_type=int)) for d, t in texts.items()}


def load_inputs(p: Paths):
    table = pq.read_table(p.release / "documents.parquet")
    rows = table.to_pylist()
    snap = p.snapshots / V1
    v1_rows = load_snapshot(snap).to_pylist()  # verified read path
    return rows, v1_rows


def reconcile(p: Paths, *, measure_tokens: bool = True, log=print) -> dict:
    rows, v1_rows = load_inputs(p)
    plan = load_plan(p.release / "candidate-plan.tsv")
    objectives = sorted({r["objective"] for r in plan.values()})
    registered = set(_registry_ids(p.registry))
    ctx = {"registered": registered, "objectives": objectives, "frames": p.frames}
    v1 = {r["document_id"]: r for r in v1_rows}
    v1_text = {d: r["text"] for d, r in v1.items()}
    cands: dict[str, dict] = {}
    texts: dict[str, str] = {}
    reasons: dict[str, list[str]] = {}
    for row in rows:
        c = candidate_of(row)
        d = record_id(c)
        c["document_id"] = row["document_id"]
        c["curated_sha256"] = row["curated_sha256"]
        text = row["text"]
        extracted = text if c["source_id"] != GOV else _read(p.gov_extracted / f"{c['text_sha256']}.txt")
        c["text_chars"] = len(extracted if extracted is not None else text)
        reasons[d] = static_reasons(c, text, extracted, ctx)
        c["curriculum"] = (c["source_id"], c["unit_id"]) in plan
        cands[d], texts[d] = c, extracted if extracted is not None else text
    log(f"static checks: {sum(not v for v in reasons.values())} of {len(cands)} pass")
    # Exact and normalised duplicates against v1 (all splits) and within the batch (first document id kept).
    v1_sha = {r["curated_sha256"]: d for d, r in v1.items()}
    v1_norm = {normalized_key(t): d for d, t in v1_text.items()}
    seen_sha: dict[str, str] = {}
    seen_norm: dict[str, str] = {}
    dup_of: dict[str, str] = {}
    for d in sorted(cands):
        c, nk = cands[d], normalized_key(texts[d])
        if c["curated_sha256"] in v1_sha or c["text_sha256"] in v1_sha:
            reasons[d].append("exact_duplicate_of_v1")
            dup_of[d] = v1_sha.get(c["curated_sha256"]) or v1_sha[c["text_sha256"]]
        elif nk in v1_norm:
            reasons[d].append("normalized_duplicate_of_v1")
            dup_of[d] = v1_norm[nk]
        elif not reasons[d]:
            if c["curated_sha256"] in seen_sha:
                reasons[d].append("exact_duplicate_within_batch")
            elif nk in seen_norm:
                reasons[d].append("normalized_duplicate_within_batch")
            seen_sha.setdefault(c["curated_sha256"], d)
            seen_norm.setdefault(nk, d)
    # Near duplicates (exact Jaccard >= 0.8 among LSH candidates) and family links (J >= 0.25), v1 + surviving batch.
    alive = {d for d, r in reasons.items() if not r}
    pool = {**v1_text, **{d: texts[d] for d in alive}}
    near, fam_pairs, lsh_stats = minhash_pairs(pool)
    log(f"near pairs {len(near)}, family pairs {len(fam_pairs)}")
    for a, b in sorted(near):
        if a in v1 and b in v1:
            continue
        if a in v1 or b in v1:
            n = b if a in v1 else a
            reasons[n].append("near_duplicate_of_v1")
            dup_of[n] = a if a in v1 else b
        else:
            reasons[max(a, b)].append("near_duplicate_within_batch")
            dup_of[max(a, b)] = min(a, b)
    alive = {d for d, r in reasons.items() if not r}
    v1_key = _v1_family_keys(p.v1_evidence)
    groups: dict[str, list[str]] = defaultdict(list)
    for d in v1:
        groups[f"fid:{v1[d]['family_id']}"].append(d)
        if d in v1_key:
            groups[f"key:{v1_key[d]}"].append(d)
    for d in alive:
        groups[f"key:{cands[d]['family_key']}"].append(d)
        if cands[d].get("family_id"):
            groups[f"pfid:{cands[d]['family_id']}"].append(d)
    keep = alive | set(v1)
    base_pairs = {p_ for p_ in fam_pairs | chain_pairs(groups) if p_[0] in keep and p_[1] in keep}
    grams = {d: gram_hashes(t) for d, t in pool.items() if d in keep}
    links: set[tuple[str, str]] = set()
    rounds = []
    for rnd in range(MAX_LEAK_ROUNDS + 1):
        new = {d: cands[d] for d in alive}
        res = assign_splits(new, v1, base_pairs | links)
        for d in res.conflicts:
            reasons[d].append("family_spans_v1_splits")
        alive -= res.conflicts
        leak = analyze(
            [(d, res.split[d], grams[d]) for d in sorted(alive | set(v1))], p.work / "leak.sqlite", lambda m: None
        )
        material = [r for r in leak if r["material"] and r["top_specific_train_docs"]]
        involving = [r for r in material if r["document_id"] in alive or r["top_specific_train_docs"][0][0] in alive]
        rounds.append({"round": rnd, "material_heldout": len(material), "material_involving_batch": len(involving), "links": len(links)})  # fmt: skip
        log(f"leakage round {rnd}: {len(involving)} material cases involve the batch ({len(material)} total)")
        if not involving:
            break
        for r in involving:
            links.add(tuple(sorted((r["document_id"], r["top_specific_train_docs"][0][0]))))
    else:
        for r in involving:
            for d in (r["document_id"], r["top_specific_train_docs"][0][0]):
                if d in alive:
                    reasons[d].append("heldout_leakage_unresolved")
        alive = {d for d, r in reasons.items() if not r}
    # Canonical records, admission_violations, rule precheck.
    records: dict[str, DocumentRecord] = {}
    extras: dict[str, dict] = {}
    ext_versions = _rule_extraction_versions(cands, alive)
    technical: dict[str, list[str]] = {}
    for d, c in sorted(cands.items()):
        c["review_eligible"] = d in alive
        c["family_id"] = res.family.get(d) if d in alive else None
        c["provisional_split"] = res.split.get(d) if d in alive else None
        rec = to_record(c)
        records[d] = rec
        extras[d] = {"rejection_reasons": sorted(set(reasons[d])), "quality_flags": c["quality_flags"]}
        if c["language_tag"] != c["language"]:
            extras[d]["language_tag"] = c["language_tag"]
        if d in alive:
            viol = [
                v for v in admission_violations(rec, allowed_licenses=SUPPORTED_LICENSES) if v not in SIGNATURE_STAGE
            ]
            pre = rule_precheck(rec, SOURCES[c["source_id"]], ext_versions[c["source_id"]])
            technical[d] = viol + ([f"rule:{pre}"] if pre else [])
            if technical[d]:
                reasons[d] += technical[d]
    alive = {d for d, r in reasons.items() if not r}
    for d in cands:
        extras[d]["rejection_reasons"] = sorted(set(reasons[d]))
        if d not in alive and records[d].approval_status.value != "quarantined":
            records[d] = DocumentRecord.model_validate({**records[d].model_dump(), "approval_status": "quarantined", "split": "unassigned", "family_id": None})  # fmt: skip
    # Whole-corpus audit (the scalable audit verified_rows_scalable applies) on the predicted v2 = v1 + eligible batch.
    from rina.data.scale.audit import audit_rows

    v2_rows = [{"document_id": d, "split": r["split"], "text": r["text"]} for d, r in v1.items()]
    v2_rows += [
        {"document_id": d, "split": records[d].split.value, "text": _curated(texts[d], cands[d])} for d in sorted(alive)
    ]
    audit = audit_rows(sorted(v2_rows, key=lambda r: r["document_id"]))
    fam_map = {d: v1[d]["family_id"] for d in v1} | {d: records[d].family_id for d in alive}
    split_map = {d: v1[d]["split"] for d in v1} | {d: records[d].split.value for d in alive}
    leaks = split_leakage(fam_map, split_map)
    cfg = SnapshotConfig(allowed_licenses=SUPPORTED_LICENSES)
    pred_rows = [(d, r["curated_sha256"], r["split"], r["family_id"]) for d, r in v1.items()]
    pred_rows += [(d, cands[d]["curated_sha256"], records[d].split.value, records[d].family_id) for d in alive]
    tokens = count_tokens({d: _curated(texts[d], cands[d]) for d in alive} | {d: r["text"] for d, r in v1.items()}, p.tokenizer) if measure_tokens else {}  # fmt: skip
    v1_unchanged = all(res.split[d] == v1[d]["split"] and res.family[d] == v1[d]["family_id"] for d in v1)
    report = build_report(p, rows, v1, cands, records, reasons, alive, dup_of, audit, leaks, rounds, lsh_stats, tokens, pred_rows, cfg, v1_unchanged)  # fmt: skip
    write_outputs(p, cands, records, extras, alive, report, objectives, plan)
    return report


def _read(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.exists() else None


def _curated(extracted: str, c: Mapping) -> str:
    return curate_text(extracted, c["source_id"])[0]


def _registry_ids(path: Path) -> list[str]:
    reg = SourceRegistry.load(path)
    return sorted(reg._by_id)


def _v1_family_keys(ev: Path) -> dict[str, str]:
    out = {}
    for line in (ev / "candidates-processed.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            c = json.loads(line)
            if c.get("family_key"):
                out[record_id(c)] = c["family_key"]
    return out


def _rule_extraction_versions(cands: Mapping[str, dict], alive: set[str]) -> dict[str, str]:
    """One extraction version per source rule (``HeteroFamilyRule.extraction_version``): the most frequent among eligible docs."""
    by: dict[str, Counter] = defaultdict(Counter)
    for d in alive:
        by[cands[d]["source_id"]][cands[d]["extraction_version"]] += 1
    out = defaultdict(str, {s: sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] for s, c in by.items()})
    return out


# ------------------------------------------------------------------------------------------------------------- report
def build_report(
    p,
    rows,
    v1,
    cands,
    records,
    reasons,
    alive,
    dup_of,
    audit,
    leaks,
    rounds,
    lsh_stats,
    tokens,
    pred_rows,
    cfg,
    v1_unchanged,
):
    root = json.loads((p.work / "promoted" / "release-manifest.json").read_text())
    audit_json = json.loads((p.release / "audit.json").read_text())
    pending = _pending_ids(p)
    expansion = _expansion_hashes(p)
    pool = {}
    for d, c in cands.items():
        in_exp = d in expansion and expansion[d] == c["text_sha256"]
        pool[d] = (
            "expansion_owner_statement_2026-12-04"
            if in_exp
            else "legacy_pending_review"
            if d in pending
            else "unattributed"
        )
    q = Counter()
    for d in cands:
        if d not in alive:
            q.update(set(reasons[d]))
    first_reason = Counter(sorted(set(reasons[d]))[0] for d in cands if d not in alive)

    def by(key, ids):
        return dict(sorted(Counter(key(d) for d in ids).items()))

    eligible_split = {d: records[d].split.value for d in alive}
    tok_new = {
        s: sum(tokens.get(d, 0) for d in alive if eligible_split[d] == s) for s in ("train", "validation", "test")
    }
    tok_dom = defaultdict(lambda: defaultdict(int))
    for d in alive:
        tok_dom[cands[d]["domain"]][eligible_split[d]] += tokens.get(d, 0)
    v1_tok = defaultdict(int)
    for d, r in v1.items():
        v1_tok[r["split"]] += tokens.get(d, 0)
    v1_dom = defaultdict(int)
    for d, r in v1.items():
        if r["split"] == "train":
            v1_dom[r["domain"]] += tokens.get(d, 0)
    pend_not_promoted = {d: s for d, s in pending.items() if d not in cands}
    return {
        "generated_by": "scripts/fi_corpus_reconcile.py reconcile (deterministic; metadata only, no corpus text)",
        "inputs": {
            "hf_dataset": REPO,
            "hf_commit": COMMIT,
            "release": RELEASE,
            "documents_parquet_sha256": PARQUET_SHA,
            "root_release_manifest_sha256": sha256_hex((p.work / "promoted" / "release-manifest.json").read_bytes()),
            "quarantine_dataset": f"{QREPO}@{QCOMMIT}",
            "expansion_parquet_sha256": EXPANSION_SHA,
            "govinfo_archive_sha256": GOV_ARCHIVE_SHA,
            "v1_snapshot": V1,
            "tokenizer_model_sha256": TOKENIZER_SHA,
        },
        "manifest_reconciliation": {
            "root_manifest": {
                "admitted": root["admitted"],
                "pending_review": root["pending_review"],
                "pending_by_source": root["pending_review_by_source"],
            },
            "root_admitted_equals_v1_snapshot": root["admitted"] == len(v1),
            "pending_review_files": "candidates/review-000..005.jsonl (1,498 rows, all split=unassigned)",
            "pending_review_rows": len(pending),
            "promoted": len(cands),
            "promoted_audit_json": audit_json["promoted"],
            "promoted_by_pool": by(lambda d: pool[d], cands),
            "promoted_by_pool_and_source": by(lambda d: f"{pool[d]}|{cands[d]['source_id']}", cands),
            "pending_ids_also_in_expansion_promoted_from_expansion": sum(
                1 for d in cands if d in pending and pool[d].startswith("expansion")
            ),
            "pending_not_promoted": len(pend_not_promoted),
            "pending_not_promoted_by_source": dict(sorted(Counter(pend_not_promoted.values()).items())),
            "promoted_in_v1": sum(1 for d in cands if d in v1),
            "explanation": (
                "1,162 = the v1 frozen snapshot (unchanged). 1,498 = candidates/review-*.jsonl awaiting technical admission. "
                "The 2,483 promoted = documents from the owner-approved expansion parquet (quarantine repo) plus legacy pending candidates; "
                "pending ids that the expansion also holds were promoted in their expansion version. Pending rows not promoted stay pending. "
                "None of the 2,483 is a v1 document. The root manifest was not updated by the promotion commit; neither number is an admission."
            ),
        },  # fmt: skip
        "counts": {
            "promoted": len(cands),
            "eligible": len(alive),
            "quarantined": len(cands) - len(alive),
            "quarantined_by_reason_any": dict(sorted(q.items())),
            "quarantined_by_first_reason": dict(sorted(first_reason.items())),
            "eligible_by_domain": by(lambda d: cands[d]["domain"], alive),
            "quarantined_by_domain": by(lambda d: cands[d]["domain"], set(cands) - alive),
            "eligible_by_source": by(lambda d: cands[d]["source_id"], alive),
            "quarantined_by_source": by(lambda d: cands[d]["source_id"], set(cands) - alive),
            "eligible_by_split": by(lambda d: eligible_split[d], alive),
            "eligible_by_domain_split": by(lambda d: f"{cands[d]['domain']}|{eligible_split[d]}", alive),
            "needs_individual_decision_quality_flags": sum(1 for d in alive if cands[d]["quality_flags"]),
            "eligible_with_normalized_language_tag": sum(1 for d in alive if cands[d]["language_tag"] != "en"),
        },  # fmt: skip
        "duplicates": {
            "of_v1": {
                k: sum(1 for d in cands if k in reasons[d])
                for k in ("exact_duplicate_of_v1", "normalized_duplicate_of_v1", "near_duplicate_of_v1")
            },
            "within_batch": {
                k: sum(1 for d in cands if k in reasons[d])
                for k in (
                    "exact_duplicate_within_batch",
                    "normalized_duplicate_within_batch",
                    "near_duplicate_within_batch",
                )
            },
            "near_threshold": NEAR_DUP_THRESHOLD,
            "family_jaccard": FAMILY_JACCARD,
            "lsh": lsh_stats,
            "pairs": sorted([d, dup_of[d]] for d in dup_of),
        },  # fmt: skip
        "splits_and_leakage": {
            "v1_assignments_unchanged": v1_unchanged,
            "batch_documents_joined_v1_families": sum(
                1 for d in alive if records[d].family_id in {r["family_id"] for r in v1.values()}
            ),
            "family_split_leaks_v2": len(leaks),
            "leakage_rounds": rounds,
            "scalable_audit_v2": {
                k: audit[k]
                for k in (
                    "documents",
                    "documents_by_split",
                    "near_pairs_total",
                    "candidates_verified",
                    "oversize_buckets",
                    "ok",
                    "sha256",
                )
            }
            | {
                "exact_cross_split_pairs": len(audit["exact_cross_split_pairs"]),
                "near_pairs_cross_split": len(audit["near_pairs_cross_split"]),
            },
        },  # fmt: skip
        "tokens_frozen_v1_tokenizer": {
            "unit": "SentencePiece pieces per curated document (tokenizer-bpe8192, no BOS/EOS), summed",
            "batch_eligible_by_split": tok_new,
            "batch_eligible_by_domain_split": {k: dict(v) for k, v in sorted(tok_dom.items())},
            "v1_by_split": dict(v1_tok),
            "v1_train_by_domain": dict(sorted(v1_dom.items())),
            "f5_train_tokens_non_v1": tok_new["train"],
            "genesis_train_tokens_v1_plus_v2": v1_tok["train"] + tok_new["train"],
        },  # fmt: skip
        "predicted_snapshot": {
            "snapshot_id": predicted_snapshot_id(pred_rows, cfg),
            "documents": len(pred_rows),
            "config_allowed_licenses": sorted(cfg.allowed_licenses),
            "assumes": "every eligible document is approved by the signed rules exactly as listed, govinfo curated by curate_records",
        },  # fmt: skip
    }


def _pending_ids(p: Paths) -> dict[str, str]:
    out = {}
    for f in sorted((p.work / "promoted" / "candidates").glob("review-*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["document_id"]] = r["source_id"]
    return out


def _expansion_hashes(p: Paths) -> dict[str, str]:
    f = p.work / "quarantine-repo" / EXPANSION
    if not f.exists():
        return {}
    return {
        r["document_id"]: r["text_sha256"] for r in pq.read_table(f, columns=["document_id", "text_sha256"]).to_pylist()
    }


def write_outputs(p, cands, records, extras, alive, report, objectives, plan) -> None:
    out = p.out
    (out / "admission").mkdir(parents=True, exist_ok=True)
    lines = []
    for d in sorted(cands):
        c = cands[d]
        cur = plan.get((c["source_id"], c["unit_id"]))
        lines.append(json.dumps({
            "document_id": d, "status": "eligible" if d in alive else "quarantined", "reasons": extras[d]["rejection_reasons"],
            "record": json.loads(records[d].model_dump_json()), "extras": extras[d],
            "curated_sha256": c["curated_sha256"], "evidence_digest": record_digest(records[d], extras[d]),
            "curriculum": None if cur is None else {"phase": cur["phase"], "objective_sha256": tsha(cur["objective"]), "objective_is_metadata_only": True},
        }, sort_keys=True, ensure_ascii=False))  # fmt: skip
    (out / "inventory.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    approval_docs = []
    rule_files = {}
    for sid in sorted({cands[d]["source_id"] for d in alive}):
        mine = [records[d] for d in sorted(alive) if cands[d]["source_id"] == sid]
        manifest = build_evidence_manifest(mine, {r.document_id: extras[r.document_id] for r in mine})
        (out / "admission" / f"{sid}.evidence-manifest.jsonl").write_bytes(manifest)
        sample = [record_id(c) for c in select_sample([cands[r.document_id] for r in mine], sid)]
        flagged = [r.document_id for r in mine if extras[r.document_id]["quality_flags"]]
        spec = SOURCES[sid]
        frame = p.frames / f"{sid}.json"
        draft = {
            "rule_id": f"fi-v2-{sid}", "source_id": sid, "family": spec["family"],
            "frame_sha256": [PARQUET_SHA] + ([sha256_hex(frame.read_bytes())] if frame.exists() else []),
            "seed": 20261203, "extraction_version": mine[0].extraction_version, "sample_document_ids": sample,
            "decision_log_sha256": PENDING, "evidence_manifest_sha256": sha256_hex(manifest),
            "allowed_license_ids": spec["allowed"], "domain": spec["domain"], "language": "en",
            "required_rights_markers": spec["required"], "forbidden_evidence_markers": [], "min_sample": 50,
            "not_synthetic_basis": PENDING, "signer": PENDING, "signed_on": PENDING,
        }  # fmt: skip
        rule_path = out / "admission" / f"{sid}.rule.UNSIGNED.json"
        rule_path.write_text(json.dumps(draft, indent=1, sort_keys=True) + "\n")
        rule_files[sid] = sha256_hex(rule_path.read_bytes())
        to_decide = sorted(set(sample) | set(flagged))
        dec = [json.dumps({"document_id": d, "decision": "", "reviewer": "", "reason": "", "evidence": [], "decided_at": ""}, sort_keys=True) for d in to_decide]  # fmt: skip
        (out / "review" / sid).mkdir(parents=True, exist_ok=True)
        (out / "review" / sid / "decisions.UNSIGNED.jsonl").write_text("\n".join(dec) + "\n")
        for r in mine:
            approval_docs.append({
                "document_id": r.document_id, "source_id": sid, "domain": r.domain, "split": r.split.value,
                "extracted_sha256": r.extracted_sha256, "curated_sha256": cands[r.document_id]["curated_sha256"],
                "evidence_digest": record_digest(r, extras[r.document_id]),
                "must_decide_individually": r.document_id in to_decide,
            })  # fmt: skip
    approval = {
        "kind": "nightfall-zero consolidated admission approval (v2 batch)", "status": "UNSIGNED DRAFT",
        "reference": {"hf_commit": COMMIT, "release": RELEASE, "documents_parquet_sha256": PARQUET_SHA, "v1_snapshot": V1, "tokenizer_model_sha256": TOKENIZER_SHA},
        "documents": approval_docs, "documents_sha256": digest_of(approval_docs), "document_count": len(approval_docs),
        "rule_drafts_sha256": rule_files, "predicted_snapshot_id": report["predicted_snapshot"]["snapshot_id"],
        "rights_scope": "United States only",
        "attests": [
            "I reviewed the listed documents (at least every must_decide_individually document) and their recorded evidence.",
            "Each document's own license/rights status allows reuse within the United States rights scope.",
            "The text is human-authored source material; curriculum objectives are metadata and are not in any document text.",
        ],
        "statement": "", "not_synthetic_basis": "", "signer": "", "signed_on": "", "checklist_attested": None,
    }  # fmt: skip
    (out / "consolidated-approval.UNSIGNED.json").write_text(json.dumps(approval, indent=1, sort_keys=True) + "\n")
    report["drafts"] = {"rules": rule_files, "consolidated_approval_documents_sha256": approval["documents_sha256"],
                        "decisions_to_make": sum(1 for a in approval_docs if a["must_decide_individually"])}  # fmt: skip
    report["synthetic_exclusion"] = {
        "curriculum_records": len(plan), "curriculum_objective_sha256": sorted(tsha(o) for o in objectives),
        "objective_found_in_any_batch_text": sum(1 for d in cands if "curriculum_objective_in_text" in extras[d]["rejection_reasons"]),
        "possible_generated_text": sorted(d for d in cands if "possible_generated_text" in extras[d]["rejection_reasons"]),
        "project_authored_text": sorted(d for d in cands if "project_authored_text" in extras[d]["rejection_reasons"]),
        "curriculum_originals": _curriculum_originals(p, cands, plan),
    }  # fmt: skip
    (out / "reconciliation-report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")


def _curriculum_originals(p: Paths, cands, plan) -> dict:
    """Re-derive each curriculum document from its original bytes (pinned commit) with the repo extractor; compare digests."""
    from rina.data.scale.pyrepos import SPECS, extract, git_blob_sha1

    res = Counter()
    for c in cands.values():
        if (c["source_id"], c["unit_id"]) not in plan:
            continue
        f = p.work / "originals" / f"{raw_digest(c)}.bin"
        if not f.exists():
            res["original_not_fetched"] += 1
            continue
        data = f.read_bytes()
        blob_ok = any(e == f"git_blob_sha1:{git_blob_sha1(data)}" for e in c["rights_evidence"])
        text_ok = tsha(extract(SPECS[c["source_id"]], data.decode("utf-8"))[0]) == c["text_sha256"]
        res["blob_and_text_reproduced" if blob_ok and text_ok else "mismatch"] += 1
    return dict(res)


# ------------------------------------------------------------------------------------------------------------- owner steps
def _inventory(p: Paths) -> dict[str, dict]:
    return {
        (j := json.loads(x))["document_id"]: j
        for x in (p.out / "inventory.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    }


def _filled(v: str | None) -> bool:
    return bool(v) and v.strip().lower() not in PLACEHOLDERS | {"pending_owner"}


def decision_problems(log: bytes) -> list[str]:
    """A recordable decision (``ReviewQueue.decide`` rules): approve|reject, a reviewer, a reason, approval evidence, a time."""
    out = []
    for d in parse_decisions(log):
        if d.decision not in {"approve", "reject"}:
            out.append(f"{d.document_id}: decision must be approve or reject")
        if not _filled(d.reviewer) or not _filled(d.reason) or not _filled(d.decided_at):
            out.append(f"{d.document_id}: reviewer, reason and decided_at are required")
        if d.decision == "approve" and not d.evidence:
            out.append(f"{d.document_id}: approval requires evidence")
        if d.decision == "reject" and not REASON_TAG.match(d.reason.strip()):
            out.append(f"{d.document_id}: rejection reason needs a [rights]/[authorship]/[quality]/[other] tag")
    return out


def deferrable(p: Paths) -> dict[str, set[str]]:
    """Per source: quality-flagged documents that are NOT in the source's review sample. Deferring them (they stay candidates,
    outside v2) does not weaken the sample gate, which needs a decision for every SAMPLE document."""
    inv = _inventory(p)
    out: dict[str, set[str]] = {}
    for rule_path in sorted((p.out / "admission").glob("*.rule.UNSIGNED.json")):
        rule = json.loads(rule_path.read_text())
        sample = set(rule["sample_document_ids"])
        out[rule["source_id"]] = {
            d for d, j in inv.items()
            if j["status"] == "eligible" and j["record"]["source_id"] == rule["source_id"] and j["extras"]["quality_flags"] and d not in sample
        }  # fmt: skip
    return out


def review_plan(p: Paths) -> dict:
    """What each source needs before it can be admitted on its own: sample documents to review, deferrable flagged documents."""
    draft = json.loads((p.out / "consolidated-approval.UNSIGNED.json").read_text())
    defer = deferrable(p)
    rows: dict[str, Counter] = {}
    for a in draft["documents"]:
        c = rows.setdefault(a["source_id"], Counter())
        c["documents"] += 1
        c[f"split_{a['split']}"] += 1
        deferred = a["document_id"] in defer.get(a["source_id"], set())
        c["deferrable_flagged"] += deferred
        c["to_review"] += a["must_decide_individually"] and not deferred
        c["admitted_after_review"] += not deferred
    return {sid: dict(c) for sid, c in sorted(rows.items())}


def tranche_tokens(p: Paths, sources: Iterable[str], defer_flagged: bool = True) -> dict:
    """Train/validation/test tokens (frozen v1 tokenizer, curated text) of the eligible documents of ``sources`` that an
    approval with these options would admit (deferred flagged documents excluded)."""
    inv = _inventory(p)
    wanted = set(sources)
    deferred = set().union(*deferrable(p).values()) if defer_flagged else set()
    ids = {
        d
        for d, j in inv.items()
        if j["status"] == "eligible" and j["record"]["source_id"] in wanted and d not in deferred
    }
    texts = {d: t for d, t in _texts(p, inv).items() if d in ids}
    counts = count_tokens(
        {d: _curated(t, {"source_id": inv[d]["record"]["source_id"]}) for d, t in texts.items()}, p.tokenizer
    )
    out: dict = {"documents": len(ids), "by_split": Counter(), "train_by_domain": Counter()}
    for d, n in counts.items():
        rec = inv[d]["record"]
        out["by_split"][rec["split"]] += n
        if rec["split"] == "train":
            out["train_by_domain"][rec["domain"]] += n
    return {k: dict(v) if isinstance(v, Counter) else v for k, v in out.items()}


def approval_selection(
    p: Paths, *, rejects: Mapping[str, str], sources: set[str] | None, defer_flagged: bool
) -> tuple[dict, dict, set[str]]:
    """Verify the draft and select the same documents for unsigned preview or owner approval."""
    draft = json.loads((p.out / "consolidated-approval.UNSIGNED.json").read_text())
    if digest_of(draft["documents"]) != draft["documents_sha256"]:
        raise SystemExit("the approval draft changed after reconcile; re-run reconcile")
    known = {a["source_id"] for a in draft["documents"]}
    if sources is not None and (not sources or sources - known):
        raise SystemExit(f"unknown or empty --sources: {sorted((sources or set()) - known)}")
    deferred = set().union(*deferrable(p).values()) if defer_flagged else set()
    listed = {
        a["document_id"]: a
        for a in draft["documents"]
        if (sources is None or a["source_id"] in sources) and a["document_id"] not in deferred
    }
    unknown = sorted(set(rejects) - set(listed))
    if unknown:
        raise SystemExit(f"rejections for documents not in the draft: {unknown[:5]}")
    return draft, listed, deferred


def record_approval(
    p: Paths,
    *,
    signer: str,
    statement: str,
    basis: str,
    checklist: bool,
    rejects: Mapping[str, str],
    sources: set[str] | None = None,
    defer_flagged: bool = False,
    extra_evidence: Iterable[str] = (),
    expected_snapshot_id: str | None = None,
) -> dict:
    """OWNER ONLY: write decisions, signed rules and the signed consolidated approval from the owner's own words.

    ``sources``: approve only these sources now (each source is admitted by its own signed rule; the others stay pending and
    can be approved later in a NEW batch). ``defer_flagged``: leave every deferrable flagged document (``deferrable``) out of
    this approval; they stay candidates. Documents of a selected source in its review sample must all be decided."""
    if not all(_filled(x) for x in (signer, statement, basis)):
        raise SystemExit("signer, statement and basis must be the owner's own non-placeholder words")
    draft, listed, deferred = approval_selection(p, rejects=rejects, sources=sources, defer_flagged=defer_flagged)
    now = datetime.now(UTC).replace(microsecond=0).isoformat()
    signed_dir = p.out / "admission" / "signed"
    signed_dir.mkdir(parents=True, exist_ok=True)
    ev = [f"owner_statement:{statement}", "scope:united_states_only", f"checklist_attestation:{'supplied' if checklist else 'not_supplied'}"]  # fmt: skip
    ev += list(extra_evidence)
    rules = {}
    for sid in sorted({a["source_id"] for a in listed.values()}):
        log_path = p.out / "review" / sid / "decisions.jsonl"
        if log_path.exists():
            raise SystemExit(f"{log_path} exists; decision logs are append-only and are not overwritten")
        must = [a["document_id"] for a in listed.values() if a["source_id"] == sid and (a["must_decide_individually"] or a["document_id"] in rejects)]  # fmt: skip
        lines = []
        for d in sorted(must):
            rej = rejects.get(d)
            lines.append(ReviewDecision(document_id=d, decision="reject" if rej else "approve", reviewer=signer, decided_at=now,
                                        reason=rej or "Owner consolidated approval (fi v2 batch).", evidence=ev).model_dump_json())  # fmt: skip
        log = ("\n".join(lines) + "\n").encode()
        probs = decision_problems(log)
        if probs:
            raise SystemExit("decisions not recordable:\n  " + "\n  ".join(probs))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_bytes(log)
        rule_draft = json.loads((p.out / "admission" / f"{sid}.rule.UNSIGNED.json").read_text())
        rule_draft |= {
            "decision_log_sha256": sha256_hex(log),
            "not_synthetic_basis": basis,
            "signer": signer,
            "signed_on": now[:10],
        }
        rule = HeteroFamilyRule.model_validate(rule_draft)
        (signed_dir / f"{sid}.rule.json").write_text(
            json.dumps(json.loads(rule.model_dump_json()), indent=1, sort_keys=True) + "\n"
        )
        shutil.copy(p.out / "admission" / f"{sid}.evidence-manifest.jsonl", signed_dir)
        rules[sid] = sha256_hex((signed_dir / f"{sid}.rule.json").read_bytes())
    approved = [a for a in listed.values() if a["document_id"] not in rejects]
    signed = {**draft, "status": "SIGNED", "draft_documents_sha256": draft["documents_sha256"], "documents": approved,
              "documents_sha256": digest_of(approved), "document_count": len(approved), "rejected": dict(sorted(rejects.items())),
              "signed_rules_sha256": rules, "statement": statement, "not_synthetic_basis": basis, "signer": signer,
              "signed_on": now, "checklist_attested": checklist, "sources": sorted({a["source_id"] for a in approved}),
              "deferred": sorted(d for d in deferred if draft_ids_source(draft, d) in {a["source_id"] for a in listed.values()})}  # fmt: skip
    if expected_snapshot_id:
        signed["predicted_snapshot_id"] = expected_snapshot_id
    (p.out / "consolidated-approval.json").write_text(json.dumps(signed, indent=1, sort_keys=True) + "\n")
    return {"approved": len(approved), "rejected": len(rejects), "rules": rules}


def draft_ids_source(draft: dict, document_id: str) -> str | None:
    return next((a["source_id"] for a in draft["documents"] if a["document_id"] == document_id), None)


def _texts(p: Paths, inv: Mapping[str, dict]) -> dict[str, str]:
    """Extracted text per batch document (the text ``apply_hetero_rule`` hashes against ``extracted_sha256``)."""
    out = {}
    for row in pq.read_table(
        p.release / "documents.parquet", columns=["document_id", "source_id", "extracted_sha256", "text"]
    ).to_pylist():
        d = row["document_id"]
        if d in inv and inv[d]["status"] == "eligible":
            out[d] = (
                row["text"] if row["source_id"] != GOV else _read(p.gov_extracted / f"{row['extracted_sha256']}.txt")
            )
    return out


def freeze(p: Paths, *, dry_run: bool) -> dict:
    inv = _inventory(p)
    if dry_run:
        rep = json.loads((p.out / "reconciliation-report.json").read_text())
        return {"dry_run": True, "predicted_snapshot_id": rep["predicted_snapshot"]["snapshot_id"], "written": False}
    ap_path = p.out / "consolidated-approval.json"
    if not ap_path.exists():
        raise SystemExit("no signed consolidated approval: nothing is frozen (approved batch size 0)")
    ap = json.loads(ap_path.read_text())
    if ap.get("status") != "SIGNED" or not all(
        _filled(ap.get(k)) for k in ("signer", "signed_on", "statement", "not_synthetic_basis")
    ):
        raise SystemExit("consolidated approval is not signed")
    if digest_of(ap["documents"]) != ap["documents_sha256"]:
        raise SystemExit("consolidated approval document list does not match its digest")
    texts = _texts(p, inv)
    recs = {d: DocumentRecord.model_validate(j["record"]) for d, j in inv.items() if j["status"] == "eligible"}
    extras = {d: j["extras"] for d, j in inv.items()}
    approved: list[DocumentRecord] = []
    excluded = {}
    for rp in sorted((p.out / "admission" / "signed").glob("*.rule.json")):
        rule = HeteroFamilyRule.model_validate_json(rp.read_text())
        log = (p.out / "review" / rule.source_id / "decisions.jsonl").read_bytes()
        probs = decision_problems(log)
        if probs:
            raise SystemExit("decision log not recordable:\n  " + "\n  ".join(probs))
        if sha256_hex(rp.read_bytes()) != ap["signed_rules_sha256"].get(rule.source_id):
            raise SystemExit(f"{rp.name} differs from the rule the approval signed")
        gate = sample_gate(list(rule.sample_document_ids), parse_decisions(log))
        deferred = set(ap.get("deferred", []))  # stay candidates; never admitted by this freeze
        mine = [r for r in recs.values() if r.source_id == rule.source_id and r.document_id not in deferred]
        ok, ex = apply_hetero_rule(rule, mine, extras, {r.document_id: texts[r.document_id] for r in mine}, log, (rp.parent / f"{rule.source_id}.evidence-manifest.jsonl").read_bytes())  # fmt: skip
        approved += ok
        excluded[rule.source_id] = {"excluded": ex, "gate": gate}
    want = {a["document_id"] for a in ap["documents"]}
    got = {r.document_id for r in approved}
    if got != want:
        raise SystemExit(
            f"signed rules approve {len(got)} documents, the signed approval lists {len(want)}; nothing frozen"
        )
    cur, ctexts, trace = curate_records(approved, texts)
    v1_tab = load_snapshot(p.snapshots / V1).to_pylist()
    v1_recs = [DocumentRecord.model_validate({k: v for k, v in r.items() if k != "text"}) for r in v1_tab]
    all_texts = dict(ctexts) | {r["document_id"]: r["text"] for r in v1_tab}
    snap = freeze_snapshot(v1_recs + cur, all_texts, p.snapshots, SnapshotConfig(allowed_licenses=SUPPORTED_LICENSES))
    rep = {"snapshot": snap.name, "documents": len(v1_recs) + len(cur), "v1_documents": len(v1_recs), "batch_documents": len(cur),
           "verify_problems": verify_snapshot(snap), "per_source": excluded,
           "removed_chars_total": sum(sum(t.values()) for t in trace.values()),
           "predicted_snapshot_id_matched": snap.name == ap["predicted_snapshot_id"]}  # fmt: skip
    (p.out / "freeze-report.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    r = sub.add_parser("reconcile")
    r.add_argument("--no-tokens", action="store_true")
    o = sub.add_parser("record-approval", help="OWNER ONLY")
    o.add_argument("--signer", required=True)
    o.add_argument("--statement", required=True, help="the owner's verbatim approval statement")
    o.add_argument("--not-synthetic-basis", required=True)
    o.add_argument(
        "--checklist-attested", action="store_true", help="only if every must-decide document's checklist was done"
    )
    o.add_argument("--reject", action="append", default=[], metavar="DOC_ID=[class] reason")
    o.add_argument("--sources", help="comma-separated source ids to approve now (default: all)")
    o.add_argument("--defer-flagged", action="store_true", help="leave quality-flagged non-sample documents for later")
    sub.add_parser("review-plan")
    f = sub.add_parser("freeze")
    f.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    p = Paths()
    if a.cmd == "fetch":
        out = fetch(p)
    elif a.cmd == "reconcile":
        rep = reconcile(p, measure_tokens=not a.no_tokens)
        out = {
            "counts": rep["counts"],
            "predicted_snapshot": rep["predicted_snapshot"],
            "tokens": rep["tokens_frozen_v1_tokenizer"],
        }
    elif a.cmd == "record-approval":
        rejects = dict(x.split("=", 1) for x in a.reject)
        srcs = set(a.sources.split(",")) if a.sources else None
        out = record_approval(p, signer=a.signer, statement=a.statement, basis=a.not_synthetic_basis, checklist=a.checklist_attested, rejects=rejects, sources=srcs, defer_flagged=a.defer_flagged)  # fmt: skip
    elif a.cmd == "review-plan":
        out = review_plan(p)
    else:
        out = freeze(p, dry_run=a.dry_run)
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
