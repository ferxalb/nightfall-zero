"""F2-RS01 job plans, budget arithmetic and authorization binding. Imports no cloud SDK and no torch.

The owner authorizes ONE additional exposure (USD 2.00 including startup, idle, storage and compute) across all
plans below. ``require_plan_approval`` checks that exact plan digests are signed AND that the sum of the worst cases
(+ storage reserve) cannot exceed the signed limit, so the whole matrix fits before any GPU is allocated.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path

from infra.modal.plan import GPU_ID_A100_80GB, JobPlan

APP_NAME = "nightfall-zero-rs01"
CONFIG_DIR = "configs/f2/rs01-20261203"
F1_SEEDS = (20261202, 20261203, 20261204)
CONTROL_SEEDS = (20261202, 20261203)
TIER1_ARMS = tuple(f"{role}-s{seed}" for seed in F1_SEEDS for role in ("f1ref", "f1rs01"))
TIER2_ARMS = tuple(f"{role}-s{seed}" for seed in CONTROL_SEEDS for role in ("gru", "dense"))
ALL_ARMS = TIER1_ARMS + TIER2_ARMS
OWNER = "Fernando Albornoz"
ACTION = "f2-rs01"
SPEND_LIMIT_USD = Decimal("2.00")
STORAGE_USD_PER_GIB_MONTH = 0.09  # 0.0225 per 0.25 GiB-month, the rate used in the earlier F2 reports
STORAGE_RESERVE_MONTHS = 1.0

TIER1 = JobPlan(
    name="f2-rs01-tier1-f1-router-pairs",
    kind="gpu",
    gpu=GPU_ID_A100_80GB,
    gpu_count=1,
    cpu_cores=2.0,
    memory_gib=8.0,
    est_duration_s=450,
    timeout_s=700,
    max_retries=0,
    est_extra_infra_usd=0.05,
    est_storage_gib=0.4,
    termination=(
        "per-arm 200 s / USD 0.16 engine guards; no new arm that could end past the provider timeout of 700 s; "
        "one A100-80GB; no retries"
    ),
)
TIER2 = JobPlan(
    name="f2-rs01-tier2-corrected-controls",
    kind="gpu",
    gpu=GPU_ID_A100_80GB,
    gpu_count=1,
    cpu_cores=2.0,
    memory_gib=8.0,
    est_duration_s=700,
    timeout_s=1200,
    max_retries=0,
    est_extra_infra_usd=0.05,
    est_storage_gib=0.6,
    termination=(
        "per-arm 340 s / USD 0.27 engine guards; no new arm that could end past the provider timeout of 1200 s; "
        "one A100-80GB; no retries"
    ),
)
BASELINES = JobPlan(
    name="f2-rs01-cpu-ngram-baselines",
    kind="cpu",
    gpu=None,
    gpu_count=0,
    cpu_cores=2.0,
    memory_gib=8.0,
    est_duration_s=90,
    timeout_s=300,
    max_retries=0,
    est_extra_infra_usd=0.0,
    est_storage_gib=0.0,
    termination="provider timeout 300 s; CPU only; never a GPU",
)
INTEGRITY = JobPlan(
    name="f2-rs01-cpu-checkpoint-integrity",
    kind="cpu",
    gpu=None,
    gpu_count=0,
    cpu_cores=2.0,
    memory_gib=8.0,
    est_duration_s=60,
    timeout_s=300,
    max_retries=0,
    est_extra_infra_usd=0.0,
    est_storage_gib=0.0,
    termination="provider timeout 300 s; CPU only; read-only on every checkpoint",
)
PLANS = {"tier1": TIER1, "tier2": TIER2, "baselines": BASELINES, "integrity": INTEGRITY}


def worst_case_total_usd() -> float:
    storage = sum(p.est_storage_gib for p in PLANS.values()) * STORAGE_USD_PER_GIB_MONTH * STORAGE_RESERVE_MONTHS
    return sum(p.worst_case_usd() for p in PLANS.values()) + storage


def expected_total_usd() -> float:
    storage = sum(p.est_storage_gib for p in PLANS.values()) * STORAGE_USD_PER_GIB_MONTH * STORAGE_RESERVE_MONTHS
    return sum(p.expected_usd() for p in PLANS.values()) + storage


def plan_digests() -> dict[str, str]:
    return {key: plan.digest() for key, plan in PLANS.items()}


def require_plan_approval(key: str, approval: dict) -> None:
    """Raise unless the owner approval binds exactly this plan, this action and a limit covering the whole matrix."""
    plan = PLANS[key]
    plan.validate()
    if approval.get("action") != ACTION or approval.get("owner") != OWNER:
        raise PermissionError("authorization is not an owner f2-rs01 approval")
    if not str(approval.get("approver", "")).strip():
        raise PermissionError("authorization lacks an approver")
    if (approval.get("plans") or {}).get(key) != plan.digest():
        raise PermissionError(f"authorization does not bind plan {key}")
    if Decimal(str(approval.get("spend_limit_usd"))) != SPEND_LIMIT_USD:
        raise PermissionError("authorization spend limit differs from the registered USD 2.00")
    if Decimal(str(round(worst_case_total_usd(), 6))) > SPEND_LIMIT_USD:
        raise PermissionError("the worst case of the registered matrix exceeds the authorized limit")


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
    files += [root / "infra/modal/rs01.py", root / "infra/modal/rs01_plan.py", root / "infra/modal/plan.py"]
    return {str(f.relative_to(root)): sha256_file(f) for f in files}


def config_digests(root: Path) -> dict[str, str]:
    digests = {name: sha256_file(root / CONFIG_DIR / f"{name}.json") for name in ALL_ARMS}
    digests["protected"] = sha256_file(root / CONFIG_DIR / "protected.json")
    return digests
