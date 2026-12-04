"""Write the UNSIGNED authorization drafts for F4-02 (GPU), the F4-01 checkpoint publication (CPU), the CPU test suite and the
F4-00-R A100 growth-integrity gate. Run from the repo root after the final code state:

    PYTHONPATH=src:. python research/f4/make_authorizations.py

The drafts carry every digest the jobs verify but ``approver`` and ``signed_on`` are EMPTY: the jobs refuse them. Only the owner signs (fills ``approver`` and ``signed_on``).
Any later edit of a bound source invalidates the digests; regenerate, review and sign again."""

import json
from pathlib import Path

from infra.modal import checks
from infra.modal import f4_01_publish_plan as pub
from infra.modal import f4_02_plan as plan
from infra.modal.f3b1_plan import recorded_f3a
from infra.modal.jobs import JOBS
from rina.training.f4_02_criteria import thresholds_digest

ROOT = Path(__file__).resolve().parents[2]


def write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    f3a = recorded_f3a(ROOT)
    write(
        ROOT / "research/f4/f4-02-authorization.draft.json",
        {
            "action": plan.ACTION,
            "owner": plan.OWNER,
            "approver": "",
            "signed_on": "",
            "tag": "20261204",
            "spend_limit_usd": str(plan.LIMIT_USD),
            "cumulative_limit_usd": str(plan.CUMULATIVE_LIMIT_USD),
            "prior_spend_usd_with_margin": "3.10",
            "prior_spend_basis": "Modal billing report (research/f4/results/billing.json, may lag): H1 0.6239 + H1b 0.3533 + H1c 0.3754 + F4-01 0.9375 + CPU validation 0.0091 = 2.2992, plus WORST CASE of the jobs that must run before F4-02 (cpu_test_suite, f4_01_publish, gpu_growth_integrity; research/f4/growth-integrity/evidence/budget-preflight.json) plus USD 0.20 delayed-billing margin, rounded up. Re-check against real billing before signing.",
            "plans": {str(s): p.digest() for s, p in plan.PLANS.items()},
            "thresholds_digest": thresholds_digest(),
            "f3a_checkpoint_sha256": {str(s): f3a[f"f1-s{s}"]["checkpoint_sha256"] for s in plan.SEEDS},
            "execution_sources": plan.execution_sources(ROOT),
            "budget": plan.budget_report(),
        },
    )
    write(
        ROOT / "research/f4/f4-01-publish-authorization.draft.json",
        {
            "action": pub.ACTION,
            "owner": plan.OWNER,
            "approver": "",
            "signed_on": "",
            "repo": pub.REPO,
            "tag": pub.TAG,
            "plan_sha256": pub.PLAN.digest(),
            "manifest_sha256": pub.manifest_digest(ROOT),
            "execution_sources": pub.execution_sources(ROOT),
            "checkpoints": pub.expected_checkpoints(ROOT),
            "protected_f3a": pub.protected_f3a(ROOT),
            "expected_usd": round(pub.PLAN.expected_usd(), 4),
            "worst_case_usd": round(pub.PLAN.worst_case_usd(), 4),
        },
    )
    write(
        ROOT / "research/f4/cpu-suite-authorization.draft.json",
        {
            "action": "cpu-test-suite (F4-02 pre-launch validation, after the F4-00-R growth-integrity and evidence-mount fix)",
            "approver": "",
            "plan_sha256": JOBS["cpu_test_suite"].digest(),
            "signed_on": "",
            "source_tree_sha256": checks.source_digest(ROOT)["sha256"],
        },
    )
    gate = JOBS["gpu_growth_integrity"]
    write(
        ROOT / "research/f4/gpu-growth-integrity-authorization.draft.json",
        {
            "action": "gpu-growth-integrity (F4-00-R functional-preservation gate on ONE A100-80GB, before any F4-02 training)",
            "approver": "",
            "plan_sha256": gate.digest(),
            "signed_on": "",
            "source_tree_sha256": checks.source_digest(ROOT)["sha256"],
            "expected_usd": round(gate.expected_usd(), 4),
            "worst_case_usd": round(gate.worst_case_usd(), 4),
            "launcher": "modal run -m infra.modal.app::run_job --job gpu_growth_integrity --authorization <signed copy>",
        },
    )


if __name__ == "__main__":
    main()
