"""Process acquired F3 candidates (streaming), write metadata-only evidence under research/f3/. Approves nothing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rina.data.scale.common import log, rank
from rina.data.scale.neardup import measure_recall
from rina.data.scale.process import doc_id, process, text_path, to_record
from rina.data.scale.report import summarize

WORK = Path("data/f3")
OUT = Path("research/f3/corpus-20261203")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recall-docs", type=int, default=120)
    ap.add_argument("--skip-recall", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, stats = process(WORK, log)
    rows.sort(key=lambda c: (c["source_id"], c["unit_id"]))
    with (OUT / "candidates-processed.jsonl").open("w", encoding="utf-8") as fh:
        for c in rows:
            fh.write(json.dumps(c, sort_keys=True, ensure_ascii=False) + "\n")
    with (OUT / "records.jsonl").open("w", encoding="utf-8") as fh:
        for c in rows:
            if c["stage"] == "acquired":
                fh.write(to_record(c).model_dump_json() + "\n")
    summary = summarize(rows)
    summary["processing"] = stats
    if not a.skip_recall:
        eligible = [c for c in rows if c.get("review_eligible") and c["text_chars"] <= 80_000]
        pick = sorted(eligible, key=lambda c: rank(20261203, f"recall:{doc_id(c)}"))[: a.recall_docs]
        texts = {doc_id(c): text_path(WORK, c).read_text(encoding="utf-8") for c in pick}
        summary["near_duplicate_recall"] = measure_recall(texts)
        summary["near_duplicate_recall"]["note"] = (
            "Variants are test-only word-edit perturbations of real acquired documents, built in memory for this "
            "measurement, never written to a corpus directory and never eligible for review or training."
        )
    (OUT / "stats.json").write_text(json.dumps(summary, indent=1, sort_keys=True, ensure_ascii=False))
    print(json.dumps(summary["stage_counts"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
