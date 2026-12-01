"""Bounded pilot-acquisition runner (RFC-001). Stops at the human boundary.

Stages: acquisition -> archive/quarantine -> extraction -> quality -> exact/normalised/near-duplicate
-> review queue. It NEVER approves, never freezes a snapshot, and refuses to run unless the source is
present in the human-maintained registry with ``robots_reviewed`` true. Contamination analysis needs a
reference set of evaluation texts; none exists yet, so it is reported as ``not_run`` (never fabricated).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from rina.data.acquisition.fetcher import Acquirer, Transport
from rina.data.acquisition.sources import SourceRegistry
from rina.data.acquisition.store import RawStore
from rina.data.acquisition.urlguard import Resolver, system_resolver
from rina.data.deduplication.dedup import brute_force_pairs, exact_key, normalized_key, shingles
from rina.data.extraction.extract import ExtractionStatus, extract
from rina.data.quality.checks import ReviewQueue, assess

MAX_URLS = 50  # pilot bound (directive: ~20-50 documents)


def run_pilot(
    registry_path: Path,
    source_id: str,
    urls: list[str],
    work_dir: Path,
    transport: Transport | None = None,
    resolver: Resolver = system_resolver,
    sleep=None,
) -> dict:
    if not 1 <= len(urls) <= MAX_URLS:
        raise ValueError(f"pilot is bounded to 1..{MAX_URLS} URLs, got {len(urls)}")
    source = SourceRegistry.load(registry_path).get(source_id)  # KeyError/PermissionError if unregistered/unreviewed
    store = RawStore(work_dir)
    kwargs = {"sleep": sleep} if sleep else {}
    acq = Acquirer(store, source, transport, resolver, **kwargs)
    report: dict = {
        "source_id": source_id,
        "stages": {"urls_requested": len(urls)},
        "failures": [],
        "approved_documents": 0,
    }
    records = []
    for u in urls:
        try:
            records.append(acq.acquire(u))
        except Exception as exc:  # recorded, never swallowed silently
            report["failures"].append({"stage": "acquisition", "url": u, "error": f"{type(exc).__name__}: {exc}"})
    archived = [r for r in records if r.status == "archived"]
    report["stages"].update(
        fetched=len(records),
        archived_urls=len(archived),
        distinct_raw_documents=len({r.sha256 for r in archived}),  # identical bytes under several URLs count once
        quarantined=len(records) - len(archived),
    )
    report["quarantine_reasons"] = dict(Counter(r.reason for r in records if r.status != "archived"))

    texts: dict[str, str] = {}
    queue = ReviewQueue(work_dir / "review")
    ext_status: Counter[str] = Counter()
    quality_fail: Counter[str] = Counter()
    sizes = []
    for r in {r.sha256: r for r in archived}.values():
        data = store.raw_path(r.sha256).read_bytes()
        res = extract(data, r.content_type)
        ext_status[res.status.value] += 1
        sizes.append(len(data))
        if res.status is not ExtractionStatus.OK:
            report["failures"].append(
                {"stage": "extraction", "url": r.url, "status": res.status.value, "warnings": list(res.warnings)}
            )
            continue
        q = assess(res.text, len(data))
        for f in q.failures:
            quality_fail[f.split("(")[0]] += 1
        texts[r.sha256] = res.text
        queue.enqueue(r.sha256, q)
    report["stages"].update(
        extracted_ok=len(texts),
        quality_passed=len(texts) - sum(quality_fail.values()),
        in_review_queue=len(queue.pending()),
    )
    report["extraction_status"], report["quality_failure_reasons"] = dict(ext_status), dict(quality_fail)

    exact = Counter(exact_key(t.encode()) for t in texts.values())
    norm = Counter(normalized_key(t) for t in texts.values())
    sh = {k: shingles(t) for k, t in texts.items()}
    report["duplicates"] = {
        "exact_duplicate_docs": sum(c - 1 for c in exact.values()),
        "normalised_duplicate_docs": sum(c - 1 for c in norm.values()),
        "near_duplicate_pairs_jaccard_ge_0.8": len(brute_force_pairs(sh, 0.8)),
    }
    report["raw_bytes"] = {"total": sum(sizes), "min": min(sizes, default=0), "max": max(sizes, default=0)}
    report["contamination"] = "not_run: no evaluation reference set exists"
    report["next"] = "human review decisions (ReviewDecision) -> frozen snapshot; neither is performed by this runner"
    (work_dir / "pilot-report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report
