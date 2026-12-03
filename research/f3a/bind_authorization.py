"""Write research/f3a/authorization.json from the CURRENT sources (stdlib only, no cloud call).

The binding is the owner's approval of exactly: these plan digests, these execution-source digests, these arm
configurations, the frozen snapshot/tokenizer hashes, the data-gate evidence and the USD 3.00 total limit. Re-run after ANY
change to a bound file; CI preflight refuses a launch whose digests differ."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from infra.modal import f3a_plan as plan  # noqa: E402

gates = json.loads((ROOT / "research/f3a/gates/data-gates.json").read_text(encoding="utf-8"))
h = gates["hashes"]
approval = {
    "action": plan.ACTION,
    "owner": plan.OWNER,
    "approver": "Fernando Albornoz (explicit owner chat authorization in the 'Execute F3-A Pretraining' task message, 2026-12-03)",
    "signed_on": "2026-12-03",
    "authorization_text": (
        "I authorize the F3-A Foundation F1 experiment only: three registered seeds 20261210, 20261211, 20261212; 1,000 "
        "optimizer updates per seed; combined additional infrastructure budget USD 3.00 including startup, idle time, "
        "storage, evaluations and execution. Dense and GRU training arms are deferred. L5 neural-control comparisons "
        "remain deferred. No architecture changes, no new optimization milestones, no new data acquisition, no synthetic "
        "training data, no pretrained weights or distillation, no tools in Genesis, no local test execution, no "
        "unauthorized retries, no automatic merge into main. The test split must not be used. Preserve all historical "
        "checkpoints. A100-80GB only; CPU work on CPU."
    ),
    "spend_limit_usd": str(plan.SPEND_LIMIT_USD),
    "worst_case_total_usd": round(plan.worst_case_total_usd(), 4),
    "expected_total_usd": round(plan.expected_total_usd(), 4),
    "execution_region": plan.REGION,
    "region_multiplier": plan.REGION_MULTIPLIER,
    "plans": plan.plan_digests(),
    "configs": plan.config_digests(ROOT),
    "execution_sources": plan.execution_sources(ROOT),
    "gate_evidence": {
        "data-gates.json": plan.sha256_file(ROOT / "research/f3a/gates/data-gates.json"),
        "accounting.json": plan.sha256_file(ROOT / "research/f3a/gates/accounting.json"),
    },
    "snapshot": h["snapshot_id"],
    "snapshot_manifest_sha256": h["snapshot_manifest_sha256"],
    "snapshot_parquet_sha256": h["snapshot_parquet_sha256"],
    "tokenizer_manifest_sha256": h["tokenizer_manifest_sha256"],
    "tokenizer_model_sha256": h["tokenizer_model_sha256"],
}
target = ROOT / "research/f3a/authorization.json"
target.write_text(json.dumps(approval, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print("wrote", target, "| worst case", approval["worst_case_total_usd"], "| expected", approval["expected_total_usd"])
