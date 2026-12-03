"""Deterministic curation of ADMITTED documents (runs only on records a signed rule approved; never on quarantine).

Curation removes only *verified extraction artifacts*: fixed wrapper text that the source adds around every document and that
carries no language content. Every rule was verified on the quarantined text by counting the documents it matches (reported by
``rule_coverage``; GovInfo wrapper rules match 449/449 eligible documents, others are not applied). Nothing is rewritten, summarised or
generated; document boundaries, source identifiers, mathematical notation and code are untouched. Packing is a separate stage
(``rina.data.learning.packing``) that reads the frozen snapshot only.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Mapping

from rina.data.provenance.schema import DocumentRecord

CURATION_VERSION = "rina-f3-curate/0.1.0"
MAX_REMOVED_CHARS = (
    1200  # the wrapper text is bounded; a rule that deletes more than this from one document is a bug: fail loudly
)

GOV = "govinfo-bills-118-scale"
RULES: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    GOV: [
        (
            "gpo_banner",
            re.compile(r"\A\[Congressional Bills 118th Congress\]\n\[From the U\.S\. Government Publishing Office\]\n"),
        ),
        ("doc_marker", re.compile(r"^<DOC>\n\n?", re.M)),
        ("separator_rule", re.compile(r"^_{40,}\n\n?", re.M)),
        ("all_footer", re.compile(r"\n[ ]*<all>[ \t]*\n?\Z")),
    ],
}


def curate_text(text: str, source_id: str) -> tuple[str, Counter[str]]:
    removed: Counter[str] = Counter()
    out = text
    for name, pat in RULES.get(source_id, []):
        out, n = pat.subn("\n" if name == "all_footer" else "", out)
        if n:
            removed[name] += n
    if not out.strip() or len(text) - len(out) > MAX_REMOVED_CHARS:
        raise ValueError("curation would remove an implausible amount of text; refusing")
    return out, removed


def rule_coverage(texts: Mapping[str, tuple[str, str]]) -> dict[str, dict[str, int]]:
    """texts: document_id -> (source_id, text). Documents matched per rule, to verify a rule before it is relied on."""
    cov: dict[str, Counter[str]] = {}
    for _, (src, text) in texts.items():
        c = cov.setdefault(src, Counter({"documents": 0}))
        c["documents"] += 1
        for name, pat in RULES.get(src, []):
            if pat.search(text):
                c[name] += 1
    return {s: dict(c) for s, c in cov.items()}


def curate_records(
    records: list[DocumentRecord], texts: Mapping[str, str]
) -> tuple[list[DocumentRecord], dict[str, str], dict[str, dict[str, int]]]:
    """Return (records with curated_sha256 + curation trace, curated texts, per-document removals). Input must be approved."""
    out, curated, trace = [], {}, {}
    for r in records:
        if r.approval_status.value != "approved":
            raise PermissionError(f"{r.document_id}: curation runs only on approved records")
        text, removed = curate_text(texts[r.document_id], r.source_id)
        curated[r.document_id] = text
        trace[r.document_id] = dict(removed)
        note = (
            f"curation:{CURATION_VERSION}:removed={dict(sorted(removed.items()))}:extracted_sha256={r.extracted_sha256}"
        )
        out.append(
            r.model_copy(
                update={
                    "curated_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "review_evidence": [*r.review_evidence, note],
                }
            )
        )
    return out, curated, trace
