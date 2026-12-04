"""OWNER ONLY. Signs the three F4 drafts, verifies every binding exactly as the workflow does, writes research/f4/LAUNCH,
commits and pushes, which starts .github/workflows/f4.yml. Refuses to sign if any verification fails.

    PYTHONPATH=src:. python research/f4/sign_and_launch.py --approver "<owner name and statement>"
"""

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from infra.modal import checks
from infra.modal import f4_01_publish_plan as pub
from infra.modal import f4_02_plan as plan
from infra.modal.jobs import JOBS
from infra.modal.plan import require_authorization

ROOT = Path(__file__).resolve().parents[2]
F4 = ROOT / "research/f4"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--approver", required=True)
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()
    if not a.approver.strip():
        raise SystemExit("approver is empty")
    tree = checks.source_digest(ROOT)["sha256"]
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    out = {}
    for key, draft in (
        ("cpu_suite", "cpu-suite-authorization.draft.json"),
        ("growth_gate", "gpu-growth-integrity-authorization.draft.json"),
        ("f4_02", "f4-02-authorization.draft.json"),
    ):
        d = json.loads((F4 / draft).read_text(encoding="utf-8"))
        d["approver"], d["signed_on"] = a.approver, day
        name = f"authorization-{draft.removesuffix('-authorization.draft.json')}-{tree[:12]}.json"
        (F4 / name).write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        out[key] = f"research/f4/{name}"
    out["publish"] = "research/f4/authorization-f4-01-publish.json"
    for key, job in (("cpu_suite", "cpu_test_suite"), ("growth_gate", "gpu_growth_integrity")):
        require_authorization(JOBS[job], ROOT / out[key])
        assert json.loads((ROOT / out[key]).read_text())["source_tree_sha256"] == tree, key
    pub.require_approval(ROOT / out["publish"], ROOT)
    for s in plan.SEEDS:
        plan.require_approval(ROOT / out["f4_02"], s, ROOT)
    if checks.source_digest(ROOT)["sha256"] != tree:
        raise SystemExit("signing changed the source tree digest")
    (F4 / "LAUNCH").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print("verified:", json.dumps(out, indent=1), "tree", tree)
    files = [*out.values(), "research/f4/LAUNCH"]
    subprocess.run(["git", "add", *files], cwd=ROOT, check=True)  # noqa: S603, S607
    msg = f"chore(f4): owner-signed authorizations for tree {tree[:12]} and LAUNCH (CPU suite, F4-01 publish, A100 gate, F4-02)"
    subprocess.run(["git", "commit", "-m", msg], cwd=ROOT, check=True)  # noqa: S603, S607
    if not a.no_push:
        subprocess.run(["git", "push", "origin", "HEAD"], cwd=ROOT, check=True)  # noqa: S603, S607


if __name__ == "__main__":
    main()
