"""Apply signed F3 rules, curate approved documents, freeze one snapshot (CPU, local files only). Needs signed rules."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from rina.data.provenance.hetero_rule import SUPPORTED_LICENSES
from rina.data.scale.admission import verify_signed
from rina.data.scale.curate import curate_records, rule_coverage
from rina.data.snapshots import SnapshotConfig, freeze_snapshot, verify_snapshot

WORK = Path("data/f3")
EV = Path("research/f3/corpus-20261203")
OUT = WORK / "snapshots"


def main() -> int:
    rep = verify_signed(
        EV,
        EV / "admission" / "signed",
        lambda r: (WORK / r.source_id / "extracted" / f"{r.extracted_sha256}.txt").read_text(encoding="utf-8"),
    )
    if not rep["signed_rules"]:
        raise SystemExit("no signed rules: nothing to freeze")
    approved = [r for v in rep["sources"].values() for r in v.pop("records")]
    texts = {
        r.document_id: (WORK / r.source_id / "extracted" / f"{r.extracted_sha256}.txt").read_text(encoding="utf-8")
        for r in approved
    }
    cov = rule_coverage({d: (r.source_id, texts[d]) for r in approved for d in [r.document_id]})
    cur, ctexts, trace = curate_records(approved, texts)
    snap = freeze_snapshot(cur, ctexts, OUT, SnapshotConfig(allowed_licenses=SUPPORTED_LICENSES))
    problems = verify_snapshot(snap)
    by = Counter()
    for r in cur:
        by[(r.source_id, r.split.value)] += len(ctexts[r.document_id].encode("utf-8"))
    dom = Counter()
    for r in cur:
        if r.split.value == "train":
            dom[r.domain] += len(ctexts[r.document_id].encode("utf-8"))
    src_tr = {s: b for (s, sp), b in by.items() if sp == "train"}
    tot = sum(dom.values())
    out = {
        "snapshot": snap.name, "documents": len(cur), "verify_problems": problems,
        "per_source": {s: {"approved": v["approved"], "excluded": v["excluded"]} for s, v in rep["sources"].items()},
        "curation_rule_coverage": cov, "removed_chars_total": sum(sum(t.values()) for t in trace.values()),
        "utf8_bytes_by_source_split": {f"{s}|{sp}": b for (s, sp), b in sorted(by.items())},
        "train_domain_share": {d: round(b / tot, 4) for d, b in sorted(dom.items())},
        "train_source_share": {s: round(b / tot, 4) for s, b in sorted(src_tr.items())},
        "max_single_source_train_share": round(max(src_tr.values()) / tot, 4),
    }  # fmt: skip
    (EV / "freeze-report.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
