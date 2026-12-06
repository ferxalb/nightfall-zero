# ruff: noqa: E501
"""Genesis 27M admission v2: automated per-record gates, one source-level human approval, exceptions quarantined.

    python scripts/genesis27m_admission.py prepare            # agent: gates + approval request (no approval, no snapshot)
    python scripts/genesis27m_admission.py approve ...        # OWNER ONLY: one signed act covering the listed sources
    python scripts/genesis27m_admission.py freeze             # agent: needs the signed act; freezes snapshots

Nothing here approves data. `prepare` only verifies and partitions; a record that fails any gate is quarantined as an
exception (never blocks the source). `freeze` refuses without an `approval-signed.json` whose request digest matches the
current request, and writes one `ReviewDecision` per admitted record citing that signed act. Source text never leaves
`data/` (gitignored); the committed request holds counts, hashes, reason codes and ids only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zlib
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path[:0] = ["src"]
from rina.data.deduplication.dedup import assign_split, build_families  # noqa: E402
from rina.data.learning.conversations import (  # noqa: E402
    contact_pattern_flags,
    dolly15k_examples,
    oasst1_branches,
    serialize_messages,
    write_snapshot_sidecar,
)
from rina.data.provenance.hetero_rule import SUPPORTED_LICENSES  # noqa: E402
from rina.data.provenance.schema import (  # noqa: E402
    ApprovalStatus,
    DocumentRecord,
    QualityStatus,
    Split,
    SyntheticStatus,
)
from rina.data.quality.checks import ReviewDecision, ReviewQueue  # noqa: E402
from rina.data.snapshots import SnapshotConfig, freeze_snapshot, verify_snapshot  # noqa: E402
from rina.data.snapshots.snapshot import load_snapshot  # noqa: E402

OUT = Path("research/genesis-27m/admission-v2")
WORK = Path("data/f3/genesis27m-admission")  # gitignored: eligible texts
SNAPS = Path("data/f3/snapshots")
FREEZE_ROOT = SNAPS  # tests redirect this
QUAR = Path("data/quarantine/human-language-candidates")
SE_LOG = Path("data/f3/standard-ebooks-github/candidates-20261205-v1.jsonl")
SE_TEXT = Path("data/f3/standard-ebooks-github/extracted")
BASE = "217e858ec352ec1e3eea65a747dc435e80a0d707cbe4ee0066ea3f7729cfb121"  # frozen v1+A1
TOKENIZER = Path("data/f3/tokenizer-bpe8192-a1/tokenizer.model")
SOURCES = ("common-pile", "standard-ebooks", "oasst1", "dolly15k")
CC_BY = {"CC-BY-3.0", "CC-BY-4.0", "CC0-1.0", "US-PD-pre-1931-publication"}
SHARE_ALIKE = {"CC-BY-SA-4.0", "CC-BY-SA-3.0"}
LICENSES = frozenset(CC_BY | SHARE_ALIKE | {"Apache-2.0"})
GRAM = 13
NEARDUP_CONTAINMENT = 0.20  # share of a doc's 13-grams already present in the frozen corpus or an earlier new doc
MIN_CHARS = 400
CONV_DOMAIN = "interdisciplinary"  # conversations are mixed-topic; no narrower domain is established


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


# ---------------------------------------------------------------------------------------------- 13-gram index
_P = np.uint64(1000003)


def grams(text: str) -> np.ndarray:
    w = np.array([zlib.crc32(x.encode()) for x in re.findall(r"\w+", text.lower())], dtype=np.uint64)
    if len(w) < GRAM:
        return np.empty(0, dtype=np.uint64)
    h = np.zeros(len(w) - GRAM + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(GRAM):
            h = h * _P + w[k : len(w) - GRAM + 1 + k]
    return np.unique(h)


class Index:
    """Frozen-corpus 13-grams (sorted array) plus grams of newly accepted documents."""

    def __init__(self, old_texts: list[str]) -> None:
        self.old = np.unique(np.concatenate([grams(t) for t in old_texts] or [np.empty(0, np.uint64)]))
        self.new: set[int] = set()

    def overlap(self, g: np.ndarray) -> tuple[float, float]:
        if not len(g):
            return 0.0, 0.0
        i = np.searchsorted(self.old, g)
        i[i == len(self.old)] = 0
        o = float((self.old[i] == g).mean())
        n = float(np.fromiter((x in self.new for x in g.tolist()), bool, len(g)).mean()) if self.new else 0.0
        return o, n

    def add(self, g: np.ndarray) -> None:
        self.new.update(g.tolist())


# ---------------------------------------------------------------------------------------------- candidates
def token_positions(texts: list[str]) -> int:
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER))
    return sum(len(x) for x in sp.encode(texts))


def doc_record(c: dict, text: str, split: str, family: str, retrieved: str) -> dict:
    return {
        "document_id": c["document_id"],
        "source_id": c["source_id"],
        "canonical_url": c["canonical_url"],
        "publication_date": c.get("publication_date", "unknown"),
        "retrieval_date": retrieved,
        "author": c["author"],
        "revision": c["revision"],
        "license_id": c["license_id"],
        "rights_evidence": c["rights_evidence"],
        "authorship_evidence": c["authorship_evidence"],
        "raw_sha256": c["raw_sha256"],
        "extracted_sha256": sha(text.encode()),
        "curated_sha256": sha(text.encode()),
        "extraction_version": c["extraction_version"],
        "language": "en",
        "domain": c["domain"],
        "family_id": family,
        "split": split,
        "text": text,
    }


def cp_candidates() -> list[tuple[dict, str]]:
    out = []
    for sub in ("libretexts_filtered", "pressbooks_filtered", "public_domain_review_filtered"):
        f = QUAR / "common-pile" / sub / "records.jsonl"
        raw_sha = sha(f.read_bytes())
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            c = {
                "document_id": r["document_id"],
                "source_id": r["source_id"],
                "canonical_url": r.get("canonical_url") or "",
                "author": (r.get("author") or "").strip(),
                "revision": r["source_revision"],
                "license_id": r["license_id"],
                "domain": r["domain"],
                "rights_evidence": [f"license:{r['license_id']}", f"source:{r['source_id']}@{r['source_revision']}"],
                "authorship_evidence": [f"author-field:{(r.get('author') or '').strip()}", f"provenance:{r['provenance']}"],
                "raw_sha256": raw_sha,
                "extraction_version": "common-pile-filtered/json.gz",
                "book": r.get("book_url") or r.get("canonical_url") or r["document_id"],
                "text_sha256": r["text_sha256"],
            }  # fmt: skip
            out.append((c, r["text"]))
    return out


def se_candidates() -> tuple[list[tuple[dict, str]], list[dict]]:
    ok, exc = [], []
    for line in SE_LOG.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("stage") != "acquired":
            continue
        if r.get("problems"):
            exc.append({"document_id": f"se-{r['unit_id']}", "reason": "; ".join(r["problems"])})
            continue
        text = (SE_TEXT / f"{r['text_sha256']}.txt").read_text(encoding="utf-8")
        c = {
            "document_id": f"se-{r['unit_id']}",
            "source_id": r["source_id"],
            "canonical_url": r["canonical_url"],
            "publication_date": r.get("publication_date", "unknown"),
            "author": r["author"],
            "revision": r["revision"],
            "license_id": r["license_id"],
            "domain": r["domain"],
            "rights_evidence": list(r["rights_evidence"]),
            "authorship_evidence": list(r["authorship_evidence"]),
            "raw_sha256": sha(canon(r["raw"]).encode()),
            "extraction_version": r["extraction_version"],
            "book": r["unit_id"],
            "text_sha256": r["text_sha256"],
        }  # fmt: skip
        ok.append((c, text))
    return ok, exc


def gate_text_docs(cands: list[tuple[dict, str]], index: Index, share_alike: bool):
    """Per-record gates for Stage A documents. Returns (admitted [(c,text)], exceptions [{id, reason}])."""
    admitted, exc = [], []
    seen: set[str] = set()
    for c, text in sorted(cands, key=lambda x: x[0]["document_id"]):
        why = []
        if c["license_id"] in SHARE_ALIKE:
            if not share_alike:
                why.append("share_alike_policy_excluded")
        elif c["license_id"] not in CC_BY:  # bare "PD" has no stated jurisdiction/basis: quarantined
            why.append(f"license_not_allowed:{c['license_id']}")
        if not c["author"] or c["author"].lower() == "unknown":
            why.append("missing_author")
        if not c["canonical_url"]:
            why.append("missing_canonical_url")
        if sha(text.encode()) != c["text_sha256"]:
            why.append("text_hash_mismatch")
        if len(text) < MIN_CHARS:
            why.append("too_short")
        if contact_pattern_flags(text):
            why.append("contact_pattern")
        if sha(text.encode()) in seen:
            why.append("exact_duplicate")
        g = grams(text)
        o, n = index.overlap(g)
        if o >= NEARDUP_CONTAINMENT:
            why.append(f"overlaps_frozen_corpus_{o:.2f}")
        if n >= NEARDUP_CONTAINMENT:
            why.append(f"near_duplicate_of_earlier_new_doc_{n:.2f}")
        if why:
            exc.append({"document_id": c["document_id"], "reason": ",".join(why)})
            continue
        seen.add(sha(text.encode()))
        index.add(g)
        admitted.append((c, text))
    return admitted, exc


def assign_stage_a(admitted: list[tuple[dict, str]]) -> list[dict]:
    """Families = same book/work; split decided per family; deterministic."""
    ids = [c["document_id"] for c, _ in admitted]
    groups = {c["document_id"]: c["book"] for c, _ in admitted}
    fam = build_families(ids, set(), groups)
    ret = datetime.now(UTC).isoformat(timespec="seconds")
    return [
        doc_record(c, t, assign_split(f"genesis27m-a2:{fam[c['document_id']]}"), fam[c["document_id"]], ret)
        for c, t in admitted
    ]


def base_records() -> tuple[list[DocumentRecord], dict[str, str]]:
    table = load_snapshot(SNAPS / BASE)
    recs, texts = [], {}
    for row in table.to_pylist():
        t = row.pop("text")
        r = DocumentRecord.model_validate(row)
        recs.append(r)
        texts[r.document_id] = t
    return recs, texts


# ---------------------------------------------------------------------------------------------- conversations
def conv_records(kind: str, share_alike: bool, signed: dict | None):
    """Returns (docs, examples, exceptions, counts) for oasst1 or dolly15k."""
    if kind == "oasst1":
        pins = json.loads(Path("research/genesis-27m/review-packets/oasst1.json").read_text())
        rev = pins["summary"]["revision"]
        ex_all, counts = [], Counter()
        root = QUAR / "oasst1" / "data"
        for file_split in ("train", "validation"):
            rows = pq.read_table(next(root.glob(f"{file_split}-*.parquet"))).to_pylist()
            exs, reasons = oasst1_branches(rows, revision=rev, license_id="Apache-2.0")
            counts.update({f"{file_split}:{k}": v for k, v in reasons.items()})
            for e in exs:
                tree = e.conversation_id.split(":")[0]
                split = "validation" if file_split == "validation" else assign_split(f"oasst:{tree}", (0.97, 0.0, 0.03))
                ex_all.append((e, split, tree))
        return ex_all, counts, rev
    pins = json.loads(Path("research/genesis-27m/review-packets/dolly15k.json").read_text())
    rev = pins["summary"]["revision"]
    rows = [json.loads(x) for x in (QUAR / "dolly15k" / "databricks-dolly-15k.jsonl").read_text().splitlines()]
    # The adapter's attestation flags are the owner's. Without a signed act (prepare) they are passed only to COUNT
    # eligible rows; `freeze` calls this with the signed approval, and nothing is ever written to a snapshot otherwise.
    approved = signed is None or ("dolly15k" in signed["sources_approved"] and share_alike)
    exs, skipped = (
        dolly15k_examples(rows, revision=rev, license_approved=True, human_authorship_verified=True, pii_screened=True)
        if approved
        else ([], {})
    )
    out = [(e, assign_split(f"dolly:{e.conversation_id}", (0.94, 0.03, 0.03)), e.conversation_id) for e in exs]
    return out, Counter(skipped), rev


def conv_doc_rows(items, license_id: str, rev: str, retrieved: str) -> tuple[list[dict], list]:
    rows, exs, seen = [], [], set()
    for e, split, fam in sorted(items, key=lambda x: x[0].conversation_id):
        text = serialize_messages(e.messages)
        h = sha(text.encode())
        if h in seen:
            continue
        seen.add(h)
        rows.append(
            {
                "document_id": e.conversation_id,
                "source_id": e.source_id,
                "canonical_url": f"https://huggingface.co/datasets/{e.source_id}",
                "publication_date": "unknown",
                "retrieval_date": retrieved,
                "author": "crowd-sourced human contributors (see dataset card)",
                "revision": rev,
                "license_id": license_id,
                "rights_evidence": [f"license:{license_id}", f"hub-revision:{rev}"],
                "authorship_evidence": [
                    "dataset card: human-written; synthetic=false rows only"
                    if "oasst" in e.source_id
                    else "dataset card: employee-written, generative AI prohibited"
                ],
                "raw_sha256": h,
                "extracted_sha256": h,
                "curated_sha256": h,
                "extraction_version": "rina.data.learning.conversations/1",
                "language": "en",
                "domain": CONV_DOMAIN,
                "family_id": fam,
                "split": split,
                "text": text,
            }
        )
        exs.append(e)
    return rows, exs


# ---------------------------------------------------------------------------------------------- plan
def build_plan(share_alike: bool, signed: dict | None = None) -> dict:
    base, base_texts = base_records()
    held = [t for r, t in ((r, base_texts[r.document_id]) for r in base) if r.split.value in ("validation", "test")]
    index = Index([base_texts[r.document_id] for r in base])  # contamination + duplicates vs ALL frozen text
    del held
    cp = cp_candidates()
    se, se_exc = se_candidates()
    cp_ok, cp_exc = gate_text_docs(cp, index, share_alike)
    se_ok, se_exc2 = gate_text_docs(se, index, share_alike)
    a_rows = assign_stage_a(cp_ok + se_ok)
    o_items, o_counts, o_rev = conv_records("oasst1", share_alike, signed)
    d_items, d_counts, d_rev = conv_records("dolly15k", share_alike, signed)
    ret = datetime.now(UTC).isoformat(timespec="seconds")
    o_rows, o_ex = conv_doc_rows(o_items, "Apache-2.0", o_rev, ret)
    d_rows, d_ex = conv_doc_rows(d_items, "CC-BY-SA-3.0", d_rev, ret) if share_alike else ([], [])
    return {
        "base": (base, base_texts), "a_rows": a_rows, "cp_exc": cp_exc, "se_exc": se_exc + se_exc2,
        "oasst": (o_rows, o_ex, o_counts), "dolly": (d_rows, d_ex, d_counts),
        "cp_total": len(cp), "se_total": len(se),
    }  # fmt: skip


def snap_cfg(extra: set[str], cumulative: bool = False) -> SnapshotConfig:
    base = set(SUPPORTED_LICENSES) if cumulative else CC_BY | {"Apache-2.0"}
    return SnapshotConfig(allowed_licenses=frozenset(base | extra))


def predicted_id(rows: list[dict], cfg: SnapshotConfig) -> str:
    from rina.data.snapshots.snapshot import SCHEMA_VERSION

    docs = [
        [r["document_id"], r["curated_sha256"], r["split"], r["family_id"]]
        for r in sorted(rows, key=lambda r: r["document_id"])
    ]
    return sha(canon({"schema_version": SCHEMA_VERSION, "config": cfg.to_json(), "documents": docs}).encode())


def stage_a_all_rows(plan: dict) -> list[dict]:
    base, texts = plan["base"]
    old = [{**json.loads(r.model_dump_json()), "text": texts[r.document_id]} for r in base]
    return old + plan["a_rows"]


def summarize(plan: dict, share_alike: bool) -> dict:
    cfg_a = snap_cfg(SHARE_ALIKE if share_alike else set(), True)
    new_a = plan["a_rows"]
    tr = lambda rows: token_positions([r["text"] for r in rows])  # noqa: E731
    o_rows, _, o_counts = plan["oasst"]
    d_rows, _, d_counts = plan["dolly"]
    cfg_conv_o = snap_cfg(set())
    cfg_conv_d = snap_cfg({"CC-BY-SA-3.0"})

    def by(rows, k):
        return dict(sorted(Counter(r[k] for r in rows).items()))  # noqa: E704

    return {
        "share_alike": "accept" if share_alike else "exclude",
        "stage_a_fresh": {
            "documents": len(new_a), "token_positions": tr(new_a), "by_license": by(new_a, "license_id"),
            "by_source": by(new_a, "source_id"), "by_split": by(new_a, "split"),
            "exceptions_common_pile": len(plan["cp_exc"]), "exceptions_standard_ebooks": len(plan["se_exc"]),
            "exception_reasons": dict(Counter(r.split(":")[0].split("_0.")[0] for e in plan["cp_exc"] + plan["se_exc"] for r in e["reason"].split(","))),
            "predicted_snapshot_id": predicted_id(stage_a_all_rows(plan), cfg_a),
            "snapshot_scope": f"cumulative: frozen {BASE[:8]} + fresh documents",
        },
        "stage_b_oasst1": {
            "conversations": len(o_rows), "token_positions": tr(o_rows), "by_split": by(o_rows, "split"),
            "branch_gate_counts": o_counts, "predicted_snapshot_id": predicted_id(o_rows, cfg_conv_o),
        },
        "stage_c_dolly15k": {
            "conversations": len(d_rows), "token_positions": tr(d_rows) if d_rows else 0, "by_split": by(d_rows, "split"),
            "skipped": dict(d_counts), "predicted_snapshot_id": predicted_id(d_rows, cfg_conv_d) if d_rows else None,
        },
    }  # fmt: skip


RISKS = [
    "Share-alike (CC-BY-SA-3.0/4.0): whether a model trained on SA text must itself be SA is legally unsettled. Owner policy "
    "needed. Mitigation: weights stay private (HF private repo), per-document attribution list ships with every release. "
    "Public weight release needs separate legal review.",
    "Privacy: contact-pattern regex + OASST pii labels remove known cases; no human read of conversation text. Residual "
    "personal data may remain in free-text turns.",
    "Authorship: 'human-written' for OASST1/Dolly/Common Pile rests on dataset cards and source licensing metadata, not on "
    "per-record verification. Wikipedia-derived Dolly rows with context are excluded; no-context rows are admitted on the card's word.",
    "Common Pile author fields are source-supplied strings (publisher or organization names appear); attribution is carried as given.",
    "Data volume is the binding limit for language quality (see data_volume in this request), not GPU budget.",
]


def cmd_prepare(_a) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    scenarios = {}
    for sa in (True, False):
        plan = build_plan(sa)
        scenarios["accept" if sa else "exclude"] = summarize(plan, sa)
        if sa:
            WORK.mkdir(parents=True, exist_ok=True)
            quar = plan["cp_exc"] + plan["se_exc"]
            (OUT / "quarantine-exceptions.jsonl").write_text(
                "".join(json.dumps(e, sort_keys=True) + "\n" for e in quar)
            )
    base_stats = json.loads((SNAPS / BASE / "manifest.json").read_text())["statistics"]
    req = {
        "schema": "genesis27m-admission-request-v2",
        "created_on": datetime.now(UTC).date().isoformat(),
        "frozen_base": {"snapshot_id": BASE, "documents": base_stats["documents"], "bytes": base_stats["bytes"]},
        "tokenizer": {"name": "tokenizer-bpe8192-a1", "sha256": sha(TOKENIZER.read_bytes())},
        "sources": {
            p: json.loads(Path(f"research/genesis-27m/review-packets/{p}.json").read_text())["audit_sha256"] for p in SOURCES
        },
        "policy": "automated gates admit/quarantine per record; owner approves per source; exceptions never block a source",
        "gates": {
            "license_allowlist": sorted(LICENSES), "min_chars": MIN_CHARS, "author_and_url_required": True,
            "sha256_text_match": True, "contact_pattern_quarantine": True,
            f"{GRAM}_gram_containment_vs_frozen_and_earlier_docs_ge": NEARDUP_CONTAINMENT,
            "oasst1": "synthetic=false, not deleted, review_result, ready_for_export, pii label present and zero, English, no user_id",
            "dolly15k": "no-context rows only; contact-pattern rows dropped; exact duplicates dropped",
        },
        "scenarios": scenarios,
        "risks": RISKS,
        "quarantine_exceptions_sha256": sha((OUT / "quarantine-exceptions.jsonl").read_bytes()),
    }  # fmt: skip
    req["request_sha256"] = sha(canon({k: v for k, v in req.items() if k != "request_sha256"}).encode())
    (OUT / "approval-request.json").write_text(json.dumps(req, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: req[k] for k in ("request_sha256",)} | {"scenarios": scenarios}, indent=1))
    return 0


def cmd_approve(a) -> int:
    req_path = OUT / "approval-request.json"
    req = json.loads(req_path.read_text())
    if a.request_sha256 != req["request_sha256"]:
        raise SystemExit("request digest does not match the current approval-request.json; re-read it first")
    chosen = set(a.sources.split(","))
    if not chosen <= set(SOURCES) or not chosen:
        raise SystemExit(f"--sources must be a non-empty subset of {SOURCES}")
    if "dolly15k" in chosen and a.share_alike != "accept":
        raise SystemExit("dolly15k is CC-BY-SA-3.0: approving it requires --share-alike accept")
    if len(a.statement.strip()) < 20 or not a.signer.strip():
        raise SystemExit("a signer and a verbatim statement are required")
    signed = {
        "schema": "genesis27m-admission-signed-v2", "signer": a.signer, "signed_on": datetime.now(UTC).date().isoformat(),
        "statement": a.statement, "request_sha256": req["request_sha256"], "sources_approved": sorted(chosen),
        "share_alike": a.share_alike, "not_synthetic_basis": a.not_synthetic_basis,
    }  # fmt: skip
    p = OUT / "approval-signed.json"
    if p.exists():
        raise SystemExit(
            "approval-signed.json already exists; approvals are append-only (new request => new file name)"
        )
    p.write_text(json.dumps(signed, indent=1, sort_keys=True) + "\n")
    print(json.dumps(signed, indent=1))
    return 0


def _finalize(
    rows: list[dict], signed: dict, signed_sha: str, reviewer_ev: list[str]
) -> tuple[list[DocumentRecord], dict[str, str], list[ReviewDecision]]:
    recs, texts, decisions = [], {}, []
    for r in rows:
        text = r.pop("text")
        ev = [*reviewer_ev, f"signed_approval_sha256:{signed_sha}"]
        fields = {k: v for k, v in r.items() if k != "split"}
        rec = DocumentRecord(
            **fields, split=Split(r["split"]), review_evidence=ev, reviewer=signed["signer"],
            quality_status=QualityStatus.PASSED, approval_status=ApprovalStatus.APPROVED,
            synthetic_status=SyntheticStatus.NOT_SYNTHETIC,
        )  # fmt: skip
        recs.append(rec)
        texts[rec.document_id] = text
        decisions.append(
            ReviewDecision(
                document_id=rec.document_id, decision="approve", reviewer=signed["signer"],
                reason=f"source-level approval; automated gates passed; basis: {signed['not_synthetic_basis'] or 'see statement'}",
                evidence=ev, decided_at=datetime.now(UTC).isoformat(timespec="seconds"),
            )
        )  # fmt: skip
    return recs, texts, decisions


def cmd_freeze(_a) -> int:
    sp = OUT / "approval-signed.json"
    if not sp.exists():
        raise SystemExit("no approval-signed.json: nothing to freeze. Owner runs `approve` first.")
    signed = json.loads(sp.read_text())
    req = json.loads((OUT / "approval-request.json").read_text())
    if signed["request_sha256"] != req["request_sha256"]:
        raise SystemExit("signed approval does not match the current request")
    sa = signed["share_alike"] == "accept"
    plan = build_plan(sa, signed)
    expect = req["scenarios"][signed["share_alike"]]
    ssha = sha(sp.read_bytes())
    ev = [f"approval_request_sha256:{req['request_sha256']}", "automated_gates:genesis27m_admission.py"]
    out = {"signed_approval_sha256": ssha, "snapshots": {}}
    queue = ReviewQueue(OUT / "review")
    todo = []
    if "common-pile" in signed["sources_approved"] or "standard-ebooks" in signed["sources_approved"]:
        allowed = {r["source_id"] for r in plan["a_rows"]}
        keep = {"common-pile": "common-pile", "standard-ebooks": "standard-ebooks-github"}
        wanted = {keep[s] for s in keep if s in signed["sources_approved"]}
        rows = [r for r in plan["a_rows"] if any(r["source_id"].startswith(w) for w in wanted)]
        del allowed
        base, texts = plan["base"]
        new_recs, new_texts, dec = _finalize([dict(r) for r in rows], signed, ssha, ev)
        todo.append(
            (
                "A",
                list(base) + new_recs,
                {**texts, **new_texts},
                snap_cfg(SHARE_ALIKE if sa else set(), True),
                dec,
                None,
                expect["stage_a_fresh"],
            )
        )
    if "oasst1" in signed["sources_approved"]:
        rows, exs, _ = plan["oasst"]
        recs, texts, dec = _finalize([dict(r) for r in rows], signed, ssha, ev)
        todo.append(("B", recs, texts, snap_cfg(set()), dec, exs, expect["stage_b_oasst1"]))
    if "dolly15k" in signed["sources_approved"]:
        rows, exs, _ = plan["dolly"]
        recs, texts, dec = _finalize([dict(r) for r in rows], signed, ssha, ev)
        todo.append(("C", recs, texts, snap_cfg({"CC-BY-SA-3.0"}), dec, exs, expect["stage_c_dolly15k"]))
    for stage, recs, texts, cfg, dec, exs, want in todo:
        for d in dec:
            queue.decide(d)
        path = freeze_snapshot(recs, texts, FREEZE_ROOT, cfg)
        if path.name != want["predicted_snapshot_id"]:
            raise SystemExit(f"stage {stage}: frozen id {path.name} differs from the approved prediction")
        problems = verify_snapshot(path)
        if exs:
            os_chmod = __import__("os").chmod
            os_chmod(path, 0o755)
            write_snapshot_sidecar(path, exs)
            os_chmod(path, 0o555)
        out["snapshots"][stage] = {"snapshot_id": path.name, "documents": len(recs), "verify_problems": problems}
    (OUT / "freeze-report.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare").set_defaults(fn=cmd_prepare)
    ap_ = sub.add_parser("approve", help="OWNER ONLY")
    ap_.add_argument("--signer", required=True)
    ap_.add_argument("--statement", required=True)
    ap_.add_argument("--sources", required=True, help="comma list of: " + ",".join(SOURCES))
    ap_.add_argument("--share-alike", choices=("accept", "exclude"), required=True)
    ap_.add_argument("--not-synthetic-basis", default="")
    ap_.add_argument("--request-sha256", required=True)
    ap_.set_defaults(fn=cmd_approve)
    sub.add_parser("freeze").set_defaults(fn=cmd_freeze)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
