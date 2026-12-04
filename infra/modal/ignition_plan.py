"""Bound plan for the one owner-authorized IGNITION-01 continuation."""

import hashlib
import json
from decimal import Decimal
from pathlib import Path

from infra.modal.f3a_plan import OWNER, REGION, expected_usd, worst_case_usd
from infra.modal.fi_plan import SNAPSHOT, SNAPSHOT_MANIFEST_SHA256, TOKENIZER, TOKENIZER_MANIFEST_SHA256
from infra.modal.plan import GPU_ID_A100_80GB, JobPlan

ROOT = Path(__file__).resolve().parents[2]
ACTION = "ignition-01"
TAG = "ignition-01-20261204"
AUTH = f"research/{ACTION}/authorization.json"
PARENT_PATH = "rina-f4-02-20261204/s20261212/g4_global_no_growth_matched_lr1e-4"
PARENT_SHA = "0881c9b65b7ffe7e8a647e8c1ef70846e3313c9c3b2f407a209671156329fd05"
PARENT_TOPOLOGY = "00e141e8fef40e67415e677129792dceccfb827efdfe0ec82e6e6224d4807ee7"
PARENT_CE = 5.112814881114053
PLAN = JobPlan(
    TAG,
    "gpu",
    GPU_ID_A100_80GB,
    1,
    2.0,
    16.0,
    650,
    1800,
    0,
    0.30,
    2.0,
    "US only; no retries; one container; hard provider timeout; private persistent output.",
)
CONFIG_PATH = "configs/fi/F1-d256-s20261219.json"
LIMIT = Decimal("3.00")


def config(root=ROOT):
    base = json.loads((root / CONFIG_PATH).read_text())
    return {
        **base,
        "name": TAG,
        "lr": 0.0001,
        "router_lr": 0.0001,
        "max_steps": 1720,
        "warmup_steps": 32,
        "max_epochs": 8,
        "max_supervised_tokens": 53_300_000,
        "max_seconds": 1420,
        "max_cost_usd": 1.5,
        "eval_every": 200,
        "patience": 3,
        "min_delta_bpb": 0.002,
        "diverge_margin_bpb": 0.06,
    }


def draft(root=ROOT):
    cfg = config(root)
    cfg_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    paths = [
        *sorted((root / "src/rina/architecture").rglob("*.py")),
        *sorted((root / "src/rina/data/learning").rglob("*.py")),
        *[
            root / name
            for name in (
                CONFIG_PATH,
                "pyproject.toml",
                "uv.lock",
                "src/rina/training/fi.py",
                "src/rina/training/ignition.py",
                "infra/modal/ignition.py",
                "infra/modal/ignition_plan.py",
                "src/rina/training/f3a.py",
                "src/rina/training/rs01.py",
                "src/rina/training/step.py",
                "src/rina/training/engine.py",
            )
        ],
    ]
    return {
        "action": ACTION,
        "owner": OWNER,
        "tag": TAG,
        "region": REGION,
        "snapshot": SNAPSHOT,
        "snapshot_manifest_sha256": SNAPSHOT_MANIFEST_SHA256,
        "tokenizer": TOKENIZER,
        "tokenizer_manifest_sha256": TOKENIZER_MANIFEST_SHA256,
        "parent_path": PARENT_PATH,
        "parent_sha256": PARENT_SHA,
        "configs": {TAG: cfg_sha},
        "plan_sha256": PLAN.digest(),
        "spend_limit_usd": str(LIMIT),
        "expected_usd": round(expected_usd(PLAN), 6),
        "worst_case_usd": round(worst_case_usd(PLAN), 6),
        "execution_sources": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
        },
    }


def require_approval(path, root=ROOT):
    approval = json.loads(Path(path).read_text())
    expected = draft(root)
    if not approval.get("approver") or not approval.get("signed_on") or not approval.get("owner_statement"):
        raise PermissionError("owner authorization missing")
    if any(approval.get(key) != value for key, value in expected.items()):
        raise PermissionError("owner authorization does not match the registered run")
    if Decimal(str(expected["worst_case_usd"])) >= LIMIT:
        raise PermissionError("registered provider bound exceeds the budget")
    return approval
