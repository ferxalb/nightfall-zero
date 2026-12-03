"""Write (or --check) the UNSIGNED draft of the F3 evaluation authorization. The owner signs by copying the draft to
research/f3b/eval-authorization.json and filling `approver` and `signed_on`; nothing paid can run without that file.
Digests bind plans, execution sources, configs, checkpoints (committed F3-A evidence), snapshot and tokenizer (F3-A authorization)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from infra.modal import f3eval_plan as plan  # noqa: E402

DRAFT = ROOT / "research/f3b/eval-authorization.draft.json"


def build() -> dict:
    f3a = json.loads((ROOT / "research/f3a/authorization.json").read_text(encoding="utf-8"))
    return {
        "action": plan.ACTION,
        "owner": plan.OWNER,
        "approver": "",
        "signed_on": None,
        "authorization_text": "DRAFT, NOT SIGNED. If signed: I authorize ONE additional infrastructure exposure of at most USD 1.50 (startup, idle time, storage and execution included) for (1) a CPU job copying the three F3-A checkpoints to the private Hugging Face repo and (2) one A100-80GB inference-only evaluation of those three checkpoints under research/f3b/eval-protocol.md. No training, no weight update, no architecture change, no new data, no synthetic training data, no pretrained weights or distillation, no tools, no test split, no retries, no automatic merge into main. Historical checkpoints are mounted read-only.",  # noqa: E501
        "spend_limit_usd": str(plan.SPEND_LIMIT_USD),
        "expected_total_usd": round(plan.expected_total_usd(), 4),
        "worst_case_total_usd": round(plan.worst_case_total_usd(), 4),
        "execution_region": ["us"],
        "plans": plan.plan_digests(),
        "execution_sources": plan.execution_sources(ROOT),
        "configs": plan.config_digests(ROOT),
        "checkpoints": plan.recorded_checkpoints(ROOT),
        "snapshot": f3a["snapshot"],
        "snapshot_manifest_sha256": f3a["snapshot_manifest_sha256"],
        "tokenizer_manifest_sha256": f3a["tokenizer_manifest_sha256"],
        "tokenizer_model_sha256": f3a["tokenizer_model_sha256"],
    }


if __name__ == "__main__":
    draft = build()
    if "--check" in sys.argv:
        current = json.loads(DRAFT.read_text(encoding="utf-8"))
        if current != draft:
            keys = sorted(k for k in set(current) | set(draft) if current.get(k) != draft.get(k))
            raise SystemExit(f"draft is stale (differs in {keys}); regenerate with this script")
        print(
            "eval-authorization draft is current; unsigned:", not current["approver"] and current["signed_on"] is None
        )
    else:
        DRAFT.write_text(json.dumps(draft, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("wrote", DRAFT.relative_to(ROOT))
