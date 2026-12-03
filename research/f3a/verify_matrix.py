"""Fail explicitly when a required F3-A arm is not completed with a verified checkpoint (no retry, no masking).

python research/f3a/verify_matrix.py <results-dir>    (prints complete=true|false for CI; exit 1 when incomplete)"""

import json
import os
import sys
from pathlib import Path

ARMS = ("f1-s20261210", "f1-s20261211", "f1-s20261212")
results = Path(sys.argv[1])
missing = []
for arm in ARMS:
    status_path, integrity_path = results / arm / "status.json", results / arm / "integrity.json"
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
        integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
        ok = (
            status.get("status") == "completed"
            and integrity["all_loadable_finite"]
            and integrity["final_model_matches_live_state"]
            and integrity["files"]["checkpoint.pt"]["step"] == 1000
        )
    except (OSError, KeyError, json.JSONDecodeError):
        ok = False
    if not ok:
        missing.append(arm)
complete = not missing
print("incomplete arms:", missing or "none")
if os.environ.get("GITHUB_OUTPUT"):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        out.write(f"complete={'true' if complete else 'false'}\n")
sys.exit(0 if complete else 1)
