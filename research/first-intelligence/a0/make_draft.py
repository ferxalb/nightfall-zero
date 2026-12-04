"""Write the UNSIGNED authorization draft for A0-deep (JOBS["gpu_a0_deep"], ONE A100-80GB, no data, no training).

    PYTHONPATH=src:. python research/first-intelligence/a0/make_draft.py

``approver`` and ``signed_on`` are EMPTY: ``require_authorization`` and ``a0_deep_plan.require_plan_approval`` refuse
the draft. Only the owner signs. The draft binds the plan digest and the exact source tree (``checks.source_digest``);
any later change to src/, infra/, tests/ or scripts/ invalidates it: regenerate, review and sign again right before
launch. Launch route: a signed copy named in research/first-intelligence/a0/LAUNCH (.github/workflows/a0-deep.yml).
"""

import json
from pathlib import Path

from infra.modal import a0_deep_plan, checks

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/first-intelligence/a0/authorization-a0-deep.draft.json"


def main() -> None:
    env = a0_deep_plan.envelope()
    if not env["within_limit"]:
        raise SystemExit(f"worst case {env['worst_case_usd']} above the A0 limit {env['a0_limit_usd']}")
    draft = {
        "action": a0_deep_plan.ACTION,
        "description": "gpu-a0-deep (First Intelligence A0-deep: kernel breakdown, achieved TFLOP/s, precision "
        "(FP32/TF32/selective BF16) with step-0 parity, fusion (torch.compile, fused AdamW, chunked CE), "
        "temporal/MoE backends and a size ladder d256..d768 + 4-loop variants on ONE A100-80GB; throwaway "
        "random-init models, torch.randint test tensors; NOT training, no data, no checkpoint)",
        "owner": a0_deep_plan.OWNER,
        "approver": "",
        "signed_on": "",
        "job": a0_deep_plan.JOB,
        "plan_sha256": env["plan_sha256"],
        "source_tree_sha256": checks.source_digest(ROOT)["sha256"],
        "a0_limit_usd": env["a0_limit_usd"],
        "expected_usd": env["expected_usd"],
        "worst_case_usd": env["worst_case_usd"],
        "gpu": "A100-80GB x1, no substitution; max_retries 0; hard timeout 840 s",
        "launcher": "modal run -m infra.modal.app::run_job --job gpu_a0_deep --authorization <signed copy>",
        "implies_no_training_authorization": True,
    }
    OUT.write_text(json.dumps(draft, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(OUT, draft["plan_sha256"], draft["source_tree_sha256"], draft["expected_usd"], draft["worst_case_usd"])


if __name__ == "__main__":
    main()
