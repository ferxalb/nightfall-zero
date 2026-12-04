"""Local, network-free CLI: snapshot verification and corpus status."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rina.data.snapshots import verify_snapshot


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rina.data.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify-snapshot", help="recompute all integrity checks for a frozen snapshot")
    v.add_argument("path", type=Path)
    b = sub.add_parser("bind-v1-tokenizer", help="bind the unchanged frozen v1 vocabulary to a verified snapshot")
    b.add_argument("tokenizer", type=Path)
    b.add_argument("origin", type=Path)
    b.add_argument("target", type=Path)
    b.add_argument("output", type=Path)
    s = sub.add_parser("status", help="report approved-corpus size from frozen snapshots (0 if none)")
    s.add_argument("--snapshots", type=Path, default=Path("data/snapshots"))
    args = ap.parse_args(argv)
    if args.cmd == "verify-snapshot":
        problems = verify_snapshot(args.path)
        for p in problems:
            print(f"FAIL: {p}", file=sys.stderr)
        print("OK" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    if args.cmd == "bind-v1-tokenizer":
        from rina.data.learning.tokenizer_binding import bind_v1_tokenizer

        print(json.dumps(bind_v1_tokenizer(args.tokenizer, args.origin, args.target, args.output), indent=2))
        return 0
    snaps = sorted(p for p in args.snapshots.glob("*/manifest.json")) if args.snapshots.is_dir() else []
    out = [{"corpus_version": p.parent.name, **json.loads(p.read_text())["statistics"]} for p in snaps]
    print(json.dumps({"frozen_snapshots": out, "approved_documents": sum(o["documents"] for o in out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
