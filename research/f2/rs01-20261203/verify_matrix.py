"""Verify the registered matrix from FETCHED volume evidence (stdlib only). Exits nonzero for any incomplete required arm.

    python research/f2/rs01-20261203/verify_matrix.py tier1|tier2|all [results_dir]

For GitHub Actions it also writes ``complete=true|false`` to $GITHUB_OUTPUT. Completed means: status.json says completed,
summary.json and integrity.json exist, all checkpoints finite and the reloaded model equals the live state."""

import json
import os
import sys
from pathlib import Path

F1_SEEDS = (20261202, 20261203, 20261204)
CONTROL_SEEDS = (20261202, 20261203)
TIER1 = tuple(f"{r}-s{s}" for s in F1_SEEDS for r in ("f1ref", "f1rs01"))
TIER2 = tuple(f"{r}-s{s}" for s in CONTROL_SEEDS for r in ("gru", "dense"))


def arm_problems(root: Path, arm: str) -> list[str]:
    d = root / arm
    problems = []
    try:
        status = json.loads((d / "status.json").read_text())
    except (OSError, json.JSONDecodeError):
        return [f"{arm}: status.json missing or unreadable"]
    if status.get("status") != "completed":
        problems.append(f"{arm}: status {status.get('status')} ({status.get('error', '')[:200]})")
    for name in ("summary.json", "integrity.json", "metrics.jsonl", "manifest.json"):
        if not (d / name).is_file():
            problems.append(f"{arm}: {name} missing")
    if (d / "integrity.json").is_file():
        integrity = json.loads((d / "integrity.json").read_text())
        if not (integrity.get("all_loadable_finite") and integrity.get("final_model_matches_live_state")):
            problems.append(f"{arm}: checkpoint integrity violation")
    return problems


def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    root = Path(sys.argv[2] if len(sys.argv) > 2 else "research/f2/rs01-20261203/results")
    arms = {"tier1": TIER1, "tier2": TIER2, "all": TIER1 + TIER2}[which]
    problems = [p for arm in arms for p in arm_problems(root, arm)]
    if which == "all":
        for name in ("baselines.json",):
            if not (root / name).is_file():
                problems.append(f"{name} missing")
    complete = not problems
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as stream:
            stream.write(f"complete={'true' if complete else 'false'}\n")
    print(json.dumps({"matrix": which, "complete": complete, "problems": problems}, indent=2))
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
