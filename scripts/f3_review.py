"""F3 human-review tooling: `packet` builds offline HTML packets, `record` imports a HUMAN-exported decision file,
`status` shows the gate. Nothing here approves documents or signs rules; admission needs a passing gate AND a
human-signed family rule (ADR-0006).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from rina.data.scale.process import text_path
from rina.data.scale.review import (
    REJECT_CLASSES,
    checklist_for,
    consolidated_docs,
    gate_status,
    import_decisions,
    packet_docs,
    select_sample,
    split_consolidated,
    write_sample,
)

WORK = Path("data/f3")
EV = Path("research/f3/corpus-20261203")
TEMPLATE = Path(__file__).parent / "f2_review_packet.html"
TEMPLATE_ALL = Path(__file__).parent / "f3_review_all.html"
SOURCES = ("pmc-oa-cloud", "cpython-docs-v3-10-0", "standard-ebooks-github", "govinfo-bills-118-scale")


def _cands() -> list[dict]:
    return [
        json.loads(x) for x in (EV / "candidates-processed.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()
    ]


def _sample_ids(src: str) -> list[str]:
    return [json.loads(x)["document_id"] for x in (EV / "review" / src / "sample.jsonl").read_text().splitlines()]


def cmd_packet(_: argparse.Namespace) -> int:
    cands = _cands()
    for src in SOURCES:
        sample = select_sample(cands, src)
        if not sample:
            print(f"{src}: no review-eligible documents; no packet")
            continue
        pid = write_sample(EV / "review" / src / "sample.jsonl", sample)
        docs = packet_docs(sample, lambda c: text_path(WORK, c).read_text(encoding="utf-8"))
        page = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(docs).replace("<", "\\u003c"))
        page = page.replace("__CHECKLIST__", json.dumps(checklist_for(src))).replace("__PACKET__", pid)
        page = page.replace("__CLASSES__", json.dumps(REJECT_CLASSES))
        out = WORK / "review" / src / "packet.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(page, encoding="utf-8")
        print(f"{src}: {len(docs)} documents, packet {pid[:12]} -> {out}")
    return 0


def cmd_consolidated(_: argparse.Namespace) -> int:
    cands = _cands()
    fam: dict[str, int] = {}
    for c in cands:
        if c.get("family_id"):
            fam[c["family_id"]] = fam.get(c["family_id"], 0) + 1
    docs, packets, lists = [], {}, {}
    for src in SOURCES:
        sample = select_sample(cands, src)
        packets[src] = write_sample(EV / "review" / src / "sample.jsonl", sample)
        docs += consolidated_docs(sample, lambda c: text_path(WORK, c).read_text(encoding="utf-8"), fam)
        lists[src] = checklist_for(src)
    titles = {s_: s_ for s_ in SOURCES}
    cid = hashlib.sha256(json.dumps(packets, sort_keys=True).encode()).hexdigest()[:16]
    page = TEMPLATE_ALL.read_text(encoding="utf-8")
    for key, val in (
        ("__DATA__", docs),
        ("__CHECKLISTS__", lists),
        ("__CLASSES__", list(REJECT_CLASSES)),
        ("__PACKETS__", packets),
        ("__TITLES__", titles),
    ):
        page = page.replace(key, json.dumps(val).replace("<", "\\u003c"))
    page = page.replace("__CONSOLIDATED__", json.dumps(cid))
    out = WORK / "review" / "f3-review.html"
    out.write_text(page, encoding="utf-8")
    print(f"consolidated interface: {len(docs)} documents, {len(SOURCES)} sections, id {cid} -> {out}")
    return 0


def cmd_record_all(a: argparse.Namespace) -> int:
    export = json.loads(Path(a.file).expanduser().read_text(encoding="utf-8"))
    parts = split_consolidated(export, SOURCES)
    with tempfile.TemporaryDirectory() as td:  # dry run on copies so the import is all-or-nothing across sources
        errs: list[str] = []
        for src, part in parts.items():
            real = EV / "review" / src / "decisions.jsonl"
            tmp = Path(td) / f"{src}.jsonl"
            if real.exists():
                tmp.write_bytes(real.read_bytes())
            errs += [
                f"{src}: {e}" for e in import_decisions(part, _sample_ids(src), a.reviewer, checklist_for(src), tmp)
            ]
    if errs:
        print("NOTHING RECORDED:\n  " + "\n  ".join(errs))
        return 1
    for src, part in parts.items():
        import_decisions(
            part, _sample_ids(src), a.reviewer, checklist_for(src), EV / "review" / src / "decisions.jsonl"
        )
    print("recorded")
    return 0


def cmd_record(a: argparse.Namespace) -> int:
    export = json.loads(Path(a.file).expanduser().read_text(encoding="utf-8"))
    errs = import_decisions(
        export, _sample_ids(a.source), a.reviewer, checklist_for(a.source), EV / "review" / a.source / "decisions.jsonl"
    )
    print("NOTHING RECORDED:\n  " + "\n  ".join(errs) if errs else "recorded")
    return 1 if errs else 0


def cmd_status(_: argparse.Namespace) -> int:
    for src in SOURCES:
        p = EV / "review" / src / "sample.jsonl"
        if p.exists():
            g = gate_status(_sample_ids(src), EV / "review" / src / "decisions.jsonl")
            print(src, json.dumps({k: g[k] for k in sorted(g) if k != "blocking"}, sort_keys=True))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("packet").set_defaults(fn=cmd_packet)
    r = sub.add_parser("record")
    r.add_argument("--source", required=True, choices=SOURCES)
    r.add_argument("--reviewer", required=True)
    r.add_argument("file")
    r.set_defaults(fn=cmd_record)
    sub.add_parser("consolidated").set_defaults(fn=cmd_consolidated)
    ra = sub.add_parser("record-all")
    ra.add_argument("--reviewer", required=True)
    ra.add_argument("file")
    ra.set_defaults(fn=cmd_record_all)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
