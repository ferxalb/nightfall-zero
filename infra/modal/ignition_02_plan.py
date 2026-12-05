"""One approval binds the measured pair, training code and CPU evaluation."""

import hashlib
import json
from decimal import ROUND_CEILING, Decimal

from infra.modal.ignition_plan import ROOT, config

ACTION = "ignition-02"
TAG = "ignition-02-20261204"
PARENT_TAG = "ignition-01-20261204"
PARENT_FILE = "step-001632.pt"
PARENT_SHA = "b7acae501ffd0ed863487ee1ca38ee9bbe148252c2a3201ec6f7e13f2efeab99"
AUTH = ROOT / "research" / ACTION / "authorization.json"
GPU_TIMEOUT = 600
STAGING_LIMIT = Decimal("0.10")
CPU_EVAL_RESERVE = Decimal("0.25")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def identity(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def training_config(preflight, root=ROOT):
    pair = preflight["comparison"]
    updates = pair["updates_per_arm"]
    return {
        **config(root),
        "name": TAG,
        "max_steps": updates,
        "max_epochs": 1,
        "max_supervised_tokens": pair["supervised_positions_per_arm"],
        "warmup_steps": min(16, updates // 8),
        "eval_every": max(1, (updates + 1) // 2),
        "max_seconds": 240,
        "max_cost_usd": 1.0,
    }


def execution_files(root):
    tracked = [
        *sorted((root / "src/rina").rglob("*.py")),
        *sorted((root / "infra/modal").glob("*.py")),
        *sorted((root / "scripts").glob("ignition_02*.py")),
    ]
    for name in (
        "configs/fi/F1-d256-s20261219.json",
        "pyproject.toml",
        "uv.lock",
        ".github/workflows/ignition-02.yml",
        "research/ignition-01/results/metrics.jsonl",
        "research/first-intelligence/capability/knowledge.json",
        "research/first-intelligence/capability/code_tasks.json",
    ):
        tracked.append(root / name)
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in tracked}


def campaign(preflight, root=ROOT):
    raw = {key: value for key, value in preflight.items() if key != "draft_sha256"}
    if preflight["draft_sha256"] != identity(raw) or preflight["parent"]["sha256"] != PARENT_SHA:
        raise ValueError("invalid measured preflight")
    pair = preflight["comparison"]
    if (
        preflight["planning"]["gpu_timeout_seconds"] != GPU_TIMEOUT
        or pair["precision"] != "fp32"
        or pair["generation_tokens"] != 96
        or pair["batch_size"] != 64
        or pair["sequence_length"] != 512
        or not 1 <= pair["updates_per_arm"] <= 200
        or pair["supervised_positions_per_arm"] != pair["updates_per_arm"] * 64 * 511
        or pair["a1_unique_supervised_positions_in_candidate"] * 2 != pair["supervised_positions_per_arm"]
    ):
        raise ValueError("preflight differs from the registered comparison")
    maximum = Decimal(str(preflight["planning"]["pair_projected_max_usd_with_storage"]))
    maximum = (maximum + STAGING_LIMIT + CPU_EVAL_RESERVE).quantize(Decimal(".01"), rounding=ROUND_CEILING)
    return {
        "action": ACTION,
        "owner": "Fernando Albornoz",
        "measured_preflight_sha256": preflight["draft_sha256"],
        "snapshot": preflight["v1"]["snapshot"],
        "snapshot_manifest_sha256": preflight["v1"]["manifest_sha256"],
        "tokenizer_manifest_sha256": preflight["tokenizer_manifest_sha256"],
        "configs": {TAG: identity(training_config(preflight, root))},
        "projected_max_usd": str(maximum),
        "execution_sources": execution_files(root),
    }


def require_approval(approval, preflight, root=ROOT):
    expected = campaign(preflight, root)
    if any(approval.get(key) != value for key, value in expected.items()):
        raise PermissionError("authorization differs from the measured campaign")
    if approval.get("approver") != expected["owner"] or not all(
        str(approval.get(key, "")).strip() for key in ("signed_on", "owner_statement")
    ):
        raise PermissionError("campaign owner signature missing")
    limit = Decimal(str(approval["spend_limit_usd"]))
    if not limit.is_finite() or limit < Decimal(expected["projected_max_usd"]):
        raise PermissionError("campaign exceeds the owner spending limit")
    return {**approval, "plan_sha256": identity(expected)}
