"""Write the UNSIGNED authorization draft for F5 A0 profiling (JOBS["gpu_f5_profile"], ONE A100-80GB, no data, no training).

    PYTHONPATH=src:. python research/f5/make_a0_draft.py

``approver`` and ``signed_on`` are EMPTY: ``require_authorization`` refuses the draft. Only the owner signs. The draft binds the
plan digest and the exact source tree (``checks.source_digest``); any later change to src/, infra/, tests/ or scripts/ invalidates
it. Regenerate, review and sign again. Launch route: a signed copy named in research/f5/LAUNCH-A0 (.github/workflows/f5-a0.yml).
"""

import json
from pathlib import Path

from infra.modal import checks
from infra.modal.f3a_plan import OWNER
from infra.modal.jobs import JOBS
from rina.training.f5_criteria import thresholds_digest

ROOT = Path(__file__).resolve().parents[2]
A0_LIMIT_USD = "1.00"


def main() -> None:
    plan = JOBS["gpu_f5_profile"]
    draft = {
        "action": "gpu-f5-profile (F5 A0: throughput, peak memory and SEI->dense parity of every F5 arm on ONE A100-80GB; "
        "throwaway random-init models, random-token test tensors; NOT training, no data, no checkpoint)",
        "owner": OWNER,
        "approver": "",
        "signed_on": "",
        "plan_sha256": plan.digest(),
        "source_tree_sha256": checks.source_digest(ROOT)["sha256"],
        "a0_limit_usd": A0_LIMIT_USD,
        "expected_usd": round(plan.expected_usd(), 4),
        "worst_case_usd": round(plan.worst_case_usd(), 4),
        "f5_budget_line": "independent of the closed H1 -> F4 campaign; F5 cumulative proposal USD 8.80 through phase A "
        "(research/f5/f5-preregistration.md amendment 1 §A6), not signed here",
        "f5_criteria_thresholds_digest": thresholds_digest(),
        "launcher": "modal run -m infra.modal.app::run_job --job gpu_f5_profile --authorization <signed copy>",
        "implies_no_training_authorization": True,
    }
    out = ROOT / "research/f5/authorization-a0-profile.draft.json"
    out.write_text(json.dumps(draft, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(out, draft["plan_sha256"], draft["source_tree_sha256"], draft["expected_usd"], draft["worst_case_usd"])


if __name__ == "__main__":
    main()
