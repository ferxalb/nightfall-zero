# ruff: noqa: E501
"""F3-A job plans, budget arithmetic and authorization binding. Imports no cloud SDK and no torch.

The owner authorizes ONE additional exposure (USD 3.00 including startup, idle time, storage, evaluations and execution)
for three Foundation F1 arms. ``require_plan_approval`` checks that exact plan digests are signed AND that the sum of the
worst cases (GPU time at the broad-US-region multiplier + CPU checks + storage reserve) cannot exceed the signed limit,
so the whole experiment fits before any GPU is allocated.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path

from infra.modal.plan import GPU_ID_A100_80GB, JobPlan

APP_NAME = "nightfall-zero-f3a"
ACTION = "f3a-f1"
OWNER = "Fernando Albornoz"
CONFIG_DIR = "configs/f3/f3a-20261210"
GATES_DIR = "research/f3a/gates"
OUTPUT_ROOT = "rina-f3a-20261210"
SEEDS = (20261210, 20261211, 20261212)
ARMS = tuple(f"f1-s{seed}" for seed in SEEDS)
SPEND_LIMIT_USD = Decimal("3.00")
REGION = ["us"]  # Modal broad region: United States (rights scope is United States only)
REGION_MULTIPLIER = 1.15  # https://modal.com/docs/guide/region-selection (broad region), read 2026-12-03
STORAGE_USD_PER_GIB_MONTH = 0.09
STORAGE_RESERVE_MONTHS = 1.0

TRAIN = JobPlan(
    name="f3a-f1-three-seeds",
    kind="gpu",
    gpu=GPU_ID_A100_80GB,
    gpu_count=1,
    cpu_cores=2.0,
    memory_gib=8.0,
    est_duration_s=1770,
    timeout_s=2700,
    max_retries=0,
    est_extra_infra_usd=0.0,
    est_storage_gib=0.3,
    termination=(
        "region us (broad, 1.15x); per-arm 800 s / USD 0.75 engine guards; no new arm that could end past the provider "
        "timeout of 2700 s; one A100-80GB; no retries; three seeds in priority order 20261210, 20261211, 20261212"
    ),
)
STAGE = JobPlan(
    name="f3a-cpu-stage-frozen-inputs",
    kind="cpu",
    gpu=None,
    gpu_count=0,
    cpu_cores=1.0,
    memory_gib=2.0,
    est_duration_s=90,
    timeout_s=600,
    max_retries=0,
    est_extra_infra_usd=0.0,
    est_storage_gib=0.05,
    termination=(
        "provider timeout 600 s; CPU only, never a GPU; downloads only the six archive parts of the private dataset "
        "ferxalb/nightfall-zero-f3-corpus, verifies every hash and writes only new paths of nz-snapshots and nz-tokenizers"
    ),
)
INTEGRITY_BEFORE = JobPlan(
    name="f3a-cpu-inputs-and-protected-before",
    kind="cpu",
    gpu=None,
    gpu_count=0,
    cpu_cores=2.0,
    memory_gib=8.0,
    est_duration_s=120,
    timeout_s=600,
    max_retries=0,
    est_extra_infra_usd=0.0,
    est_storage_gib=0.0,
    termination="provider timeout 600 s; CPU only, never a GPU; read-only on every checkpoint and input",
)
INTEGRITY_AFTER = JobPlan(
    name="f3a-cpu-checkpoint-integrity-after",
    kind="cpu",
    gpu=None,
    gpu_count=0,
    cpu_cores=2.0,
    memory_gib=8.0,
    est_duration_s=120,
    timeout_s=600,
    max_retries=0,
    est_extra_infra_usd=0.0,
    est_storage_gib=0.0,
    termination="provider timeout 600 s; CPU only, never a GPU; read-only on every checkpoint",
)
PLANS = {"stage": STAGE, "train": TRAIN, "before": INTEGRITY_BEFORE, "after": INTEGRITY_AFTER}


def _storage_usd() -> float:
    return sum(p.est_storage_gib for p in PLANS.values()) * STORAGE_USD_PER_GIB_MONTH * STORAGE_RESERVE_MONTHS


def worst_case_usd(plan: JobPlan) -> float:
    mult = REGION_MULTIPLIER if plan.kind == "gpu" else 1.0
    return (plan.worst_case_usd() - plan.est_extra_infra_usd) * mult + plan.est_extra_infra_usd


def expected_usd(plan: JobPlan) -> float:
    mult = REGION_MULTIPLIER if plan.kind == "gpu" else 1.0
    return (plan.expected_usd() - plan.est_extra_infra_usd) * mult + plan.est_extra_infra_usd


def worst_case_total_usd() -> float:
    return sum(worst_case_usd(p) for p in PLANS.values()) + _storage_usd()


def expected_total_usd() -> float:
    return sum(expected_usd(p) for p in PLANS.values()) + _storage_usd()


def plan_digests() -> dict[str, str]:
    return {key: plan.digest() for key, plan in PLANS.items()}


def budget_report(validation_positions: int, probe_positions: int, core_tokens_per_s: float = 315_325.0) -> dict:
    """Conservative exposure with the ACTUAL validation corpus size. Evaluation is charged at the measured RS01 core
    TRAINING throughput (a forward-only pass is faster, so this over-charges), twice over, for every evaluation point."""
    points = 5 + 7  # original (0, 10, 20, 50, 100) + extended (200, 300, 400, 500, 650, 800, 1000)
    eval_seconds = 2 * points * (validation_positions + probe_positions) / core_tokens_per_s
    return {
        "validation_supervised_positions": validation_positions,
        "probe_supervised_positions": probe_positions,
        "evaluation_points_per_arm": points,
        "evaluation_seconds_per_arm_conservative": eval_seconds,
        "train_seconds_per_arm_measured_upper_bound": 1000
        * 0.41,  # RS01 F1: 41 s per 100 updates incl. per-update diagnostics
        "setup_seconds_job": 240,
        "arm_seconds_conservative": 1000 * 0.41 + eval_seconds + 40,
        "job_seconds_conservative": 240 + 3 * (1000 * 0.41 + eval_seconds + 40),
        "plan_est_duration_s": TRAIN.est_duration_s,
        "plan_timeout_s": TRAIN.timeout_s,
        "region_multiplier": REGION_MULTIPLIER,
        "expected_total_usd": round(expected_total_usd(), 4),
        "worst_case_total_usd": round(worst_case_total_usd(), 4),
        "spend_limit_usd": str(SPEND_LIMIT_USD),
        "pricing": "A100-80GB 0.000747 USD/s, CPU 0.0000131 USD/core/s, memory 0.00000222 USD/GiB/s (modal.com/pricing, read 2026-12-03)",
    }


def require_plan_approval(key: str, approval: dict) -> None:
    """Raise unless the owner approval binds exactly this plan, this action and a limit covering the whole experiment."""
    plan = PLANS[key]
    plan.validate()
    if approval.get("action") != ACTION or approval.get("owner") != OWNER:
        raise PermissionError("authorization is not an owner f3a-f1 approval")
    if not str(approval.get("approver", "")).strip():
        raise PermissionError("authorization lacks an approver")
    if (approval.get("plans") or {}).get(key) != plan.digest():
        raise PermissionError(f"authorization does not bind plan {key}")
    if Decimal(str(approval.get("spend_limit_usd"))) != SPEND_LIMIT_USD:
        raise PermissionError("authorization spend limit differs from the registered USD 3.00")
    if Decimal(str(round(worst_case_total_usd(), 6))) > SPEND_LIMIT_USD:
        raise PermissionError("the worst case of the registered experiment exceeds the authorized limit")


def load_approval(path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PermissionError(f"no readable authorization: {exc}") from exc


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


def execution_sources(root: Path) -> dict[str, str]:
    """SHA-256 of every source file that determines the experiment (bound by the authorization)."""
    files = sorted((root / "src/rina/architecture").glob("*.py"))
    files += sorted((root / "src/rina/training").glob("*.py"))
    files += sorted((root / "src/rina/data/learning").glob("*.py"))
    files += [root / "infra/modal/f3a.py", root / "infra/modal/f3a_plan.py", root / "infra/modal/plan.py"]
    return {str(f.relative_to(root)): sha256_file(f) for f in files}


def config_digests(root: Path) -> dict[str, str]:
    digests = {name: sha256_file(root / CONFIG_DIR / f"{name}.json") for name in ARMS}
    digests["protected"] = sha256_file(root / CONFIG_DIR / "protected.json")
    digests["accounting"] = sha256_file(root / GATES_DIR / "accounting.json")
    return digests
