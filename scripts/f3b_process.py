# ruff: noqa: E501
"""F3-B candidate processing into a NEW, versioned evidence directory (never ``research/f3/corpus-20261203``, the hash-pinned F3-A evidence).

Same streaming ``rina.data.scale.process`` steps as ``f3_process.py`` (quality, duplicates, families, PROVISIONAL splits, leakage); metadata only; approves nothing.
LIMITATION (recorded in the output): the fixed-reference rule (documents of the F3-A validation/test splits never move, new families assigned against the
admitted F3-A set) is NOT implemented by ``process``; the splits written here are provisional and MUST NOT be used for a freeze until that rule is applied.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rina.data.scale.common import log
from rina.data.scale.process import process, to_record
from rina.data.scale.report import summarize

PINNED = Path("research/f3/corpus-20261203")  # F3-A evidence: read-only for this script
EVIDENCE_ROOT = Path("research/f3b")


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
    ap.add_argument("--tag", required=True)
    ap.add_argument("--work", default="data/f3")
    a = ap.parse_args()
    out = output_dir(a.tag)
    rows, stats = process(Path(a.work), log)
    rows.sort(key=lambda c: (c["source_id"], c["unit_id"]))
    out.mkdir(parents=True)
    with (out / "candidates-processed.jsonl").open("w", encoding="utf-8") as fh:
        for c in rows:
            fh.write(json.dumps(c, sort_keys=True, ensure_ascii=False) + "\n")
    with (out / "records.jsonl").open("w", encoding="utf-8") as fh:
        for c in rows:
            if c["stage"] == "acquired":
                fh.write(to_record(c).model_dump_json() + "\n")
    summary = summarize(rows)
    summary["processing"] = stats
    summary["limitation"] = (
        "provisional splits; the F3-A fixed-reference split rule is not applied; not usable for a freeze"
    )
    (out / "stats.json").write_text(json.dumps(summary, indent=1, sort_keys=True, ensure_ascii=False))
    print(json.dumps(summary["stage_counts"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
