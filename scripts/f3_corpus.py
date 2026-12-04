"""F3 corpus pipeline CLI. Acquisition lands in quarantine; nothing here approves, reviews or freezes a document."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rina.data.acquisition.sources import SourceRegistry
from rina.data.acquisition.store import RawStore
from rina.data.scale import gov, pmc, pydocs, pyrepos, sebooks
from rina.data.scale.common import CachedFetcher, CandidateLog, log

WORK = Path("data/f3")
REG = Path("data/registry/sources.yaml")


def cmd_acquire(a: argparse.Namespace) -> int:
    sid = {
        "pmc": pmc.SOURCE_ID,
        "pydocs": pydocs.SOURCE_ID,
        "se": sebooks.SOURCE_ID,
        "gov": gov.SOURCE_ID,
        "peps": pyrepos.PEPS_ID,
        "devguide": pyrepos.DEVGUIDE_ID,
    }[a.source]
    source = SourceRegistry.load(REG).get(sid)  # fail-closed if unregistered / robots not reviewed
    work = WORK / sid
    store = RawStore(work)
    fetcher = CachedFetcher(store, source)
    cands = CandidateLog(
        work / a.log_name
    )  # a new log name = a new versioned, append-only candidate log (older logs are never rewritten)
    extracted = work / "extracted"
    if (
        a.skip_known
    ):  # never re-acquire what an earlier corpus version already inspected (metadata only; no text is read)
        for line in Path(a.skip_known).read_text(encoding="utf-8").splitlines():
            rec = json.loads(line) if line.strip() else {}
            if rec.get("source_id") == sid:
                cands.done.add(rec["unit_id"])
    if a.source == "pmc":
        stats = pmc.run(
            fetcher,
            cands,
            extracted,
            windows=a.windows,
            per_window=a.per_window,
            target_chars=a.target_chars,
            first_window=a.first_window,
        )
    elif a.source in ("peps", "devguide"):
        stats = pyrepos.run(fetcher, cands, extracted, source_id=sid, raw_byte_budget=a.target_chars)
    elif a.source == "pydocs":
        stats = pydocs.run(fetcher, cands, extracted, raw_byte_budget=a.target_chars)
    elif a.source == "se":
        stats = sebooks.run(fetcher, cands, extracted, works=a.works, inspect_max=a.inspect_max)
    else:
        stats = gov.run(fetcher, cands, extracted, total=a.total)
    stats["network_requests_this_run"] = fetcher.network_requests
    stats["store_problems"] = store.verify()
    (
        work
        / (
            f"run-{a.source}.json"
            if a.log_name == "candidates.jsonl"
            else f"run-{a.source}-{Path(a.log_name).stem}.json"
        )
    ).write_text(json.dumps(stats, indent=1, sort_keys=True))
    log(f"done {sid}: {stats}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("acquire")
    q.add_argument("source", choices=["pmc", "pydocs", "se", "gov", "peps", "devguide"])
    q.add_argument("--windows", type=int, default=60)
    q.add_argument(
        "--first-window",
        type=int,
        default=0,
        help="PMC: first window index; F3-A used windows 0..169 (listed 170,000), so F3-B starts at 170",
    )
    q.add_argument("--per-window", type=int, default=6)
    q.add_argument("--target-chars", type=int, default=7_000_000)
    q.add_argument("--works", type=int, default=24)
    q.add_argument("--inspect-max", type=int, default=90)
    q.add_argument("--total", type=int, default=450)
    q.add_argument(
        "--log-name",
        default="candidates.jsonl",
        help="candidate log file name inside the source directory (new name = new version)",
    )
    q.add_argument(
        "--skip-known",
        default=None,
        help="candidates-processed.jsonl of an earlier corpus version: its unit ids are treated as already inspected",
    )
    q.set_defaults(fn=cmd_acquire)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
