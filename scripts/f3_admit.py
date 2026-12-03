"""F3 admission readiness: write UNSIGNED rule drafts + evidence manifests; verify rules a human placed under signed/.

Nothing here signs a rule, records a decision or admits a document. With no signed rule it says so and exits non-zero.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from rina.data.scale.admission import draft_rules, verify_signed

WORK = Path("data/f3")
EV = Path("research/f3/corpus-20261203")
ADM = EV / "admission"


def _text_of(r) -> str:
    return (WORK / r.source_id / "extracted" / f"{r.extracted_sha256}.txt").read_text(encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("draft")
    h = sub.add_parser("hash-log")
    h.add_argument("source")
    sub.add_parser("verify")
    a = ap.parse_args()
    if a.cmd == "draft":
        print(json.dumps(draft_rules(EV, ADM), indent=1, sort_keys=True))
        return 0
    if a.cmd == "hash-log":
        p = EV / "review" / a.source / "decisions.jsonl"
        print(hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "no decision log exists")
        return 0 if p.exists() else 1
    rep = verify_signed(EV, ADM / "signed", _text_of)
    for v in rep["sources"].values():
        v.pop("records")
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0 if rep["signed_rules"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
