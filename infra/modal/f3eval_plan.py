# ruff: noqa: E501
"""F3 Genesis capability evaluation: job plans, the USD 1.50 exposure bound and authorization binding. No cloud SDK, no torch.

Two jobs only, both bounded and both unable to write to a historical checkpoint:

* ``hf_save``  CPU, network ON, ``nz-checkpoints`` mounted READ-ONLY: hash-verify the three F3-A checkpoints and copy them to the private
  Hugging Face model repository (the persistent, off-Modal copy), then read the stored hashes back.
* ``eval``     one A100-80GB (region ``us``), network OFF, ``nz-checkpoints``/``nz-snapshots``/``nz-tokenizers`` READ-ONLY, results to a NEW volume.
  Inference only: no optimizer, no backward, weights hashed before and after.

``require_plan_approval`` accepts only an owner approval that binds these exact plan digests and a limit of exactly USD 1.50, and refuses
when the worst case of both plans (GPU at the broad-US-region multiplier, CPU, storage reserve) exceeds that limit.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from infra.modal.f3a_plan import ARMS, CONFIG_DIR, OWNER, REGION, REGION_MULTIPLIER, sha256_file
from infra.modal.plan import GPU_ID_A100_80GB, JobPlan

APP_NAME = "nightfall-zero-f3eval"
ACTION = "f3-eval"
SPEND_LIMIT_USD = Decimal("1.50")
EVAL_VOLUME = "nz-eval"
EVAL_ROOT = "rina-f3-eval-20261204"
HF_CHECKPOINT_REPO = "ferxalb/nightfall-zero-f3a-checkpoints"
PROTOCOL = "research/f3b/eval-protocol.md"
STORAGE_USD = (
    0.02  # reserve for the new result volume (a few MB) and transfer; Modal volume storage is not itemised at this size
)

HF_SAVE = JobPlan(
    name="f3eval-cpu-hf-checkpoint-save",
    kind="cpu",
    gpu=None,
    gpu_count=0,
    cpu_cores=2.0,
    memory_gib=4.0,
    est_duration_s=240,
    timeout_s=600,
    max_retries=0,
    est_extra_infra_usd=0.02,  # container startup, idle scaledown and HF transfer reserve (CPU, 2 cores/4 GiB for ~600 s more)
    est_storage_gib=0.0,
    termination=(
        "provider timeout 600 s; CPU only, never a GPU; nz-checkpoints mounted read-only; uploads exactly the three F3-A checkpoint.pt "
        "files (and their status.json) to the private model repo; no retry; a hash mismatch aborts before any upload"
    ),
)
EVAL = JobPlan(
    name="f3eval-gpu-inference-three-checkpoints",
    kind="gpu",
    gpu=GPU_ID_A100_80GB,
    gpu_count=1,
    cpu_cores=2.0,
    memory_gib=8.0,
    est_duration_s=480,
    timeout_s=900,
    max_retries=0,
    est_extra_infra_usd=0.15,  # GPU container startup + image pull + idle scaledown reserve (~120 s of A100-80GB at the broad-region rate)
    est_storage_gib=0.0,
    termination=(
        "region us (broad, 1.15x); internal deadline 780 s (no checkpoint starts unless 250 s remain), per-checkpoint budget 250 s, "
        "provider timeout 900 s; one A100-80GB; no retries; network blocked; checkpoints, snapshot and tokenizer mounted read-only"
    ),
)
PLANS = {"hf_save": HF_SAVE, "eval": EVAL}


def worst_case_usd(plan: JobPlan) -> float:
    mult = REGION_MULTIPLIER if plan.kind == "gpu" else 1.0
    return plan.worst_case_usd() * mult


def expected_usd(plan: JobPlan) -> float:
    mult = REGION_MULTIPLIER if plan.kind == "gpu" else 1.0
    return plan.expected_usd() * mult


def worst_case_total_usd() -> float:
    return sum(worst_case_usd(p) for p in PLANS.values()) + STORAGE_USD


def expected_total_usd() -> float:
    return sum(expected_usd(p) for p in PLANS.values()) + STORAGE_USD


def plan_digests() -> dict[str, str]:
    return {key: plan.digest() for key, plan in PLANS.items()}


def budget_report() -> dict:
    return {
        "spend_limit_usd": str(SPEND_LIMIT_USD),
        "expected_total_usd": round(expected_total_usd(), 4),
        "worst_case_total_usd": round(worst_case_total_usd(), 4),
        "by_job": {k: {"expected_usd": round(expected_usd(p), 4), "worst_case_usd": round(worst_case_usd(p), 4), "est_duration_s": p.est_duration_s, "timeout_s": p.timeout_s} for k, p in PLANS.items()},  # fmt: skip
        "storage_reserve_usd": STORAGE_USD,
        "region_multiplier": REGION_MULTIPLIER,
        "pricing": "A100-80GB 0.000747 USD/s, CPU 0.0000131 USD/core/s, memory 0.00000222 USD/GiB/s (infra/modal/plan.py, modal.com/pricing read 2026-12-02/03)",
        "headroom_usd_at_worst_case": round(float(SPEND_LIMIT_USD) - worst_case_total_usd(), 4),
    }  # fmt: skip


def require_plan_approval(key: str, approval: dict) -> None:
    plan = PLANS[key]
    plan.validate()
    if approval.get("action") != ACTION or approval.get("owner") != OWNER:
        raise PermissionError("authorization is not an owner f3-eval approval")
    if not str(approval.get("approver", "")).strip() or not approval.get("signed_on"):
        raise PermissionError("authorization lacks an approver or a signature date")
    if (approval.get("plans") or {}).get(key) != plan.digest():
        raise PermissionError(f"authorization does not bind plan {key}")
    if Decimal(str(approval.get("spend_limit_usd"))) != SPEND_LIMIT_USD:
        raise PermissionError("authorization spend limit differs from the registered USD 1.50")
    if Decimal(str(round(worst_case_total_usd(), 6))) > SPEND_LIMIT_USD:
        raise PermissionError("the worst case of the registered evaluation exceeds the authorized limit")


def load_approval(path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PermissionError(f"no readable authorization: {exc}") from exc


def recorded_checkpoints(root: Path) -> dict[str, dict]:
    """Committed F3-A evidence: checkpoint hash and final validation CE per arm (research/f3a/results/<arm>/status.json)."""
    out = {}
    for arm in ARMS:
        status = json.loads((root / "research/f3a/results" / arm / "status.json").read_text(encoding="utf-8"))
        if status["status"] != "completed":
            raise ValueError(f"{arm} is not a completed F3-A arm")
        out[arm] = {
            "checkpoint_sha256": status["checkpoint_sha256"],
            "validation_ce_at_1000": status["validation_ce_by_step"]["1000"],
        }
    return out


def execution_sources(root: Path) -> dict[str, str]:
    files = sorted((root / "src/rina/architecture").glob("*.py")) + sorted((root / "src/rina/training").glob("*.py"))
    files += sorted((root / "src/rina/data/learning").glob("*.py"))
    files += [root / "infra/modal/f3eval.py", root / "infra/modal/f3eval_plan.py", root / "infra/modal/f3a_plan.py", root / "infra/modal/plan.py", root / PROTOCOL]  # fmt: skip
    return {str(f.relative_to(root)): sha256_file(f) for f in files}


def config_digests(root: Path) -> dict[str, str]:
    return {arm: sha256_file(root / CONFIG_DIR / f"{arm}.json") for arm in ARMS}


__all__ = ["REGION", "ARMS"]
