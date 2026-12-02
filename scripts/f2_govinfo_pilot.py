"""F2 bounded local pilot: GovInfo Congressional Bills, 118th Congress, introduced versions (ADR-0006).

CPU-only, local, network egress to www.govinfo.gov only (pinned transport, robots.txt checked, >=2 s/request).
Never approves, never freezes a snapshot, never trains. Usage:

    python scripts/f2_govinfo_pilot.py [--work data/pilot/govinfo-bills-118] \
        [--evidence research/source-review/f2-govinfo-bills-118]

Raw and extracted text stay under ``--work`` (git-ignored). Metadata evidence (report, provenance records, checks,
queue, sample manifest) is copied to ``--evidence``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from rina.data.acquisition.fetcher import Acquirer
from rina.data.acquisition.govinfo import (
    MEASURE_TYPES,
    SITEMAP_URL,
    allocate,
    check_bill_document,
    content_url,
    introduced_frame,
    parse_package_id,
    parse_sitemap,
    stratified_sample,
)
from rina.data.acquisition.sources import SourceRegistry
from rina.data.acquisition.store import RawStore
from rina.data.pilot import run_pilot

SOURCE_ID = "govinfo-bills"
CONGRESS = 118
FRAME_YEARS = (2023, 2024)  # 2025 sitemap lists only 2 BILLS-118 packages (read 2026-12-02); excluded
SAMPLE_TOTAL, SAMPLE_FLOOR = 200, 5
REVIEW_TOTAL, REVIEW_FLOOR = 50, 2  # RFC-002 R3: N=50 per collection (a judgement, not a derived number)
SEED = 20261201


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", type=Path, default=Path("data/registry/sources.yaml"))
    ap.add_argument("--work", type=Path, default=Path("data/pilot/govinfo-bills-118"))
    ap.add_argument("--evidence", type=Path, default=Path("research/source-review/f2-govinfo-bills-118"))
    a = ap.parse_args()
    if (a.work / "pilot-report.json").exists():
        raise SystemExit(f"{a.work} already holds a pilot; refusing to mix runs")
    source = SourceRegistry.load(a.registry).get(SOURCE_ID)  # fail-closed if unregistered/unreviewed

    # 1. Sampling frame: sitemaps archived write-once and hashed, so the sample is reproducible from bytes.
    frame_store = RawStore(a.work / "frame")
    acq = Acquirer(frame_store, source)
    frame_files, ids = [], []
    for y in FRAME_YEARS:
        rec = acq.acquire(SITEMAP_URL.format(year=y))
        if rec.status != "archived":
            raise SystemExit(f"sitemap {rec.url} quarantined: {rec.reason}")
        got = parse_sitemap(frame_store.raw_path(rec.sha256).read_bytes())
        frame_files.append({"url": rec.url, "sha256": rec.sha256, "bytes": rec.size, "retrieved_at": rec.retrieved_at,
                            "package_ids": len(got)})  # fmt: skip
        ids += got
    frame = introduced_frame(ids, CONGRESS)
    sample = stratified_sample(frame, SAMPLE_TOTAL, SAMPLE_FLOOR, SEED)
    urls = [content_url(p) for t in MEASURE_TYPES for p in sample[t]]

    # 2. Pilot (acquire -> archive/quarantine -> extract -> quality -> provenance checks -> dedup -> queue).
    report = run_pilot(a.registry, SOURCE_ID, urls, a.work, doc_check=check_bill_document)

    # 3. Stratified human-review sample drawn from documents that reached the queue.
    checks = [json.loads(x) for x in (a.work / "provenance-checks.jsonl").read_text().splitlines()]
    queued = set(json.loads(x)["document_id"] for x in (a.work / "review/queue.jsonl").read_text().splitlines())
    strata: dict[str, list[dict]] = {t: [] for t in MEASURE_TYPES}
    for c in checks:
        if c["document_id"] in queued:
            strata[parse_package_id(c["package_id"]).measure_type].append(c)
    alloc = allocate({t: len(v) for t, v in strata.items()}, min(REVIEW_TOTAL, len(queued)), REVIEW_FLOOR)
    rank = lambda c: hashlib.sha256(f"{SEED}:review:{c['package_id']}".encode()).hexdigest()  # noqa: E731
    review = [c for t in MEASURE_TYPES for c in sorted(strata[t], key=rank)[: alloc[t]]]
    with open(a.work / "review-sample.jsonl", "w", encoding="utf-8") as fh:
        for c in review:
            fh.write(json.dumps({"document_id": c["document_id"], "package_id": c["package_id"], "url": c["url"],
                                 "decision": None}, sort_keys=True) + "\n")  # fmt: skip

    manifest = {
        "protocol": "ADR-0006 source-family review",
        "source_id": SOURCE_ID,
        "family": f"GovInfo BILLS, {CONGRESS}th Congress, introduced versions (ih/is)",
        "frame_definition": f"BILLS-{CONGRESS}* package ids in GovInfo BILLS sitemaps for years {list(FRAME_YEARS)}, "
        "version in {ih, is}; stratum = measure type",
        "frame_files": frame_files,
        "frame_sizes": {t: len(v) for t, v in frame.items()},
        "seed": SEED,
        "sample_rule": "per stratum: lowest SHA-256(f'{seed}:{package_id}'); proportional allocation, floor "
        f"{SAMPLE_FLOOR}, largest remainder",
        "sample_allocation": {t: len(v) for t, v in sample.items()},
        "sample": sample,
        "review_sample_rule": f"from queued docs: lowest SHA-256(f'{{seed}}:review:{{package_id}}') per stratum, "
        f"total {REVIEW_TOTAL}, floor {REVIEW_FLOOR}",
        "review_sample_allocation": alloc,
    }
    (a.work / "sample-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    a.evidence.mkdir(parents=True, exist_ok=True)
    for rel in ("pilot-report.json", "records.jsonl", "provenance-checks.jsonl", "acquisitions.jsonl",
                "review/queue.jsonl", "review-sample.jsonl", "sample-manifest.json"):  # fmt: skip
        shutil.copyfile(a.work / rel, a.evidence / Path(rel).name)
    print(json.dumps(report["stages"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
