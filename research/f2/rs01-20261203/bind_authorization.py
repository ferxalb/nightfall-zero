"""Write research/f2/rs01-20261203/authorization.json from the CURRENT sources (stdlib only, no cloud call).

The binding is the owner's approval of exactly: these plan digests, these execution-source digests, these arm
configurations, the frozen snapshot and tokenizer, and the USD 2.00 total limit. Re-run (and re-sign) after ANY change to
a bound file; CI preflight refuses a launch whose digests differ."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from infra.modal import rs01_plan as plan  # noqa: E402

prior = json.loads((ROOT / "research/f2/dynamics-20261203/authorization.json").read_text(encoding="utf-8"))
approval = {
    "action": plan.ACTION,
    "owner": plan.OWNER,
    "approver": "Fernando Albornoz (explicit owner chat authorization in the F2-RS01 task message, 2026-12-03)",
    "signed_on": "2026-12-03",
    "authorization_text": (
        "F2-RS01 router stability and fair controls. Maximum additional exposure USD 2.00 from the remaining F2 budget "
        "of approximately USD 3.62, including startup, idle time, storage and compute. A100-80GB only for GPU work; "
        "CPU work on CPU. Priority: paired F1 router experiments, then corrected controls; if the whole matrix cannot "
        "fit, run the highest-priority registered complete comparison. No architecture change, no OPT-06, no new "
        "dependencies, no BF16/TF32, no synthetic corpus, no pretrained weights or distillation, no tools in Genesis, "
        "no tolerance relaxation, no corpus expansion, no router z-loss, no automatic merge into main, no local tests."
    ),
    "spend_limit_usd": str(plan.SPEND_LIMIT_USD),
    "worst_case_total_usd": round(plan.worst_case_total_usd(), 4),
    "expected_total_usd": round(plan.expected_total_usd(), 4),
    "remaining_f2_budget_before_usd_approx": "3.62",
    "plans": plan.plan_digests(),
    "configs": plan.config_digests(ROOT),
    "execution_sources": plan.execution_sources(ROOT),
    "snapshot": prior["snapshot"],
    "snapshot_manifest_sha256": prior["snapshot_manifest_sha256"],
    "tokenizer_manifest_sha256": prior["tokenizer_manifest_sha256"],
}
target = ROOT / "research/f2/rs01-20261203/authorization.json"
target.write_text(json.dumps(approval, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print("wrote", target, "| worst case", approval["worst_case_total_usd"], "| expected", approval["expected_total_usd"])
