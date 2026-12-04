"""Unsigned admission-rule drafts and rule verification for F3 (ADR-0006/0007). Signs nothing, approves nothing.

``draft_rules`` writes, per source, the evidence manifest the signer is asked to inspect and a rule file whose human-only fields
(``decision_log_sha256``, ``not_synthetic_basis``, ``signer``, ``signed_on``) are the literal ``PENDING_OWNER``. Such a file does not
validate as a ``HeteroFamilyRule``, so it cannot admit anything until a human fills those fields.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rina.data.provenance.hetero_rule import (
    HeteroFamilyRule,
    apply_hetero_rule,
    build_evidence_manifest,
)
from rina.data.provenance.schema import DocumentRecord
from rina.data.scale.process import SEED

PENDING = "PENDING_OWNER"
SOURCES = {
    "pmc-oa-cloud": {
        "family": "PMC OA Cloud Service articles, individually verified CC BY / CC0 (JSON license_code and the article XML agree), published <= 2022-11-30",
        "allowed": ["CC-BY-2.0", "CC-BY-2.5", "CC-BY-3.0", "CC-BY-4.0", "CC0-1.0"],
        "domain": "natural_sciences",
        "required": ["pmc_json_license_code:", "article_xml_license", "pre_genai_basis:"],
    },
    "cpython-docs-v3-10-0": {
        "family": "CPython Doc/*.rst at commit b494f5935c92951e75597bfe1c8b1f3112fec270 (tag v3.10.0), PSF License per Doc/license.rst",
        "allowed": ["PSF-2.0"],
        "domain": "programming",
        "required": ["Doc/license.rst", "pre_genai_basis:"],
    },
    "standard-ebooks-github": {
        "family": "Standard Ebooks editions, first publication <= 1930 (US public domain by term only), not translations, edition modified <= 2022-11-30",
        "allowed": ["US-PD-pre-1931-publication"],
        "domain": "narrative_essays",
        "required": ["US term basis: first publication", "colophon_original_publication_year:", "pre_genai_basis:"],
    },
    "govinfo-bills-118-scale": {
        "family": "GovInfo BILLS-118 introduced-bill XML, 17 U.S.C. 105, no third-party-rights or private-bill markers",
        "allowed": ["US-GOV-17-USC-105"],
        "domain": "legal",
        "required": ["govinfo policies"],
    },
}


# F3-B1 programming-documentation sources (pinned commits). Drafts only: a human fills the signature fields after review.
from rina.data.provenance.hetero_rule import NOTICE_REQUIRED, PEP_PD_DEDICATION  # noqa: E402
from rina.data.scale.pyrepos import DEVGUIDE_ID, PEPS_ID, SPECS  # noqa: E402

for _sid, _spec in SPECS.items():
    _common = ["git_blob_sha1:", "pre_genai_basis:"]
    if _sid == PEPS_ID:
        SOURCES[_sid] = {
            "family": "Python PEPs at the pinned python/peps commit; license decided per document from its own Copyright section (CC0-1.0 only if it names CC0)",
            "allowed": ["CC0-1.0", PEP_PD_DEDICATION],
            "domain": "programming",
            "required": ["copyright_section:", "copyright_section_sha256:", *_common],
        }
    elif _sid == DEVGUIDE_ID:
        SOURCES[_sid] = {
            "family": "Python Developer's Guide at the pinned python/devguide commit, CC0 1.0 Universal (LICENSE)",
            "allowed": ["CC0-1.0"],
            "domain": "programming",
            "required": [*_common],
        }
    else:
        assert _spec.license_id in NOTICE_REQUIRED  # noqa: S101 - import-time table consistency check
        SOURCES[_sid] = {
            "family": f"{_spec.repo} documentation at pinned commit {_spec.commit}, {_spec.license_id}; license text and copyright notice retained per document",
            "allowed": [_spec.license_id],
            "domain": "programming",
            "required": ["license_file:", "license_text_sha256:", "copyright_notice:", *_common],
        }


def load_records(ev: Path) -> tuple[list[DocumentRecord], dict[str, dict]]:
    """Schema-v2 pending/quarantined records plus candidate-stage extras (rejection reasons, quality flags)."""
    recs = [
        DocumentRecord.model_validate_json(x)
        for x in (ev / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    extras: dict[str, dict] = {}
    for line in (ev / "candidates-processed.jsonl").read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        if c["stage"] == "acquired":
            extras[f"{c['source_id']}--{c['unit_id']}".replace(":", "--")] = {
                "rejection_reasons": c["rejection_reasons"],
                "quality_flags": c["quality_flags"],
            }
    return recs, extras


def draft_rules(ev: Path, out: Path) -> dict[str, dict]:
    recs, extras = load_records(ev)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    for sid, spec in SOURCES.items():
        mine = [r for r in recs if r.source_id == sid and r.approval_status.value == "pending_review"]
        if not mine:
            continue
        manifest = build_evidence_manifest(mine, extras)
        (out / f"{sid}.evidence-manifest.jsonl").write_bytes(manifest)
        sample = [json.loads(x)["document_id"] for x in (ev / "review" / sid / "sample.jsonl").read_text().splitlines()]
        frame = hashlib.sha256((ev / "acquisition-logs" / f"{sid}.jsonl").read_bytes()).hexdigest()
        draft = {
            "rule_id": f"f3-{sid}-v1",
            "source_id": sid,
            "family": spec["family"],
            "frame_sha256": [frame],
            "seed": SEED,
            "extraction_version": mine[0].extraction_version,
            "sample_document_ids": sample,
            "decision_log_sha256": PENDING,  # = sha256 of review/<source>/decisions.jsonl after the human review is recorded
            "evidence_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
            "allowed_license_ids": spec["allowed"],
            "domain": spec["domain"],
            "language": "en",
            "required_rights_markers": spec["required"],
            "forbidden_evidence_markers": [],
            "min_sample": 50,
            "not_synthetic_basis": PENDING,
            "signer": PENDING,
            "signed_on": PENDING,
        }
        (out / f"{sid}.rule.UNSIGNED.json").write_text(json.dumps(draft, indent=1, sort_keys=True) + "\n")
        summary[sid] = {
            "documents_in_manifest": len(mine),
            "manifest_sha256": draft["evidence_manifest_sha256"],
            "sample": len(sample),
        }
    return summary


def verify_signed(ev: Path, signed_dir: Path, texts_of) -> dict:
    """Apply every rule found in ``signed_dir`` (human-placed) and report; with none present report that explicitly."""
    recs, extras = load_records(ev)
    report: dict = {"signed_rules": 0, "sources": {}}
    for p in sorted(signed_dir.glob("*.rule.json")) if signed_dir.exists() else []:
        rule = HeteroFamilyRule.model_validate_json(p.read_text())
        log = (ev / "review" / rule.source_id / "decisions.jsonl").read_bytes()
        manifest = (p.parent / f"{rule.source_id}.evidence-manifest.jsonl").read_bytes()
        mine = [r for r in recs if r.source_id == rule.source_id]
        texts = {r.document_id: texts_of(r) for r in mine}
        approved, excluded = apply_hetero_rule(rule, mine, extras, texts, log, manifest)
        report["signed_rules"] += 1
        report["sources"][rule.source_id] = {"approved": len(approved), "excluded": excluded, "records": approved}
    return report
