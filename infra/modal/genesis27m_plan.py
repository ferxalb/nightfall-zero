"""Exact owner approval for the first Genesis 27M target-shape profile.

This plan authorizes no corpus read, training update, checkpoint, publication,
or model serving. It permits only a bounded A100 shape/throughput test on
throwaway random tensors, with all weights discarded. Training requires a
separate snapshot-bound authorization after the profile and corpus gates pass.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path

import yaml

from infra.modal.plan import GPU_ID_A100_80GB

ROOT = Path(__file__).resolve().parents[2]
OWNER = "Fernando Albornoz"
ACTION = "genesis27m-profile"
TAG = "genesis27m-profile-20261205-v1"
REGION = ["us"]
REGION_MULTIPLIER = Decimal("1.15")
GPU_USD_PER_SECOND = Decimal("0.000747")
CPU_USD_PER_CORE_SECOND = Decimal("0.0000131")
MEMORY_USD_PER_GIB_SECOND = Decimal("0.00000222")
CPU_CORES = Decimal("2")
MEMORY_GIB = Decimal("16")
TIMEOUT_SECONDS = 720
STARTUP_TIMEOUT_SECONDS = 180
ESTIMATED_SECONDS = 600
EXTRA_INFRA_USD = Decimal("0.05")
LIMIT_USD = Decimal("0.90")
GITHUB_ACTIONS_LINUX_USD_PER_MINUTE = Decimal("0.006")
GITHUB_ACTIONS_MAX_JOB_MINUTES = 25
GITHUB_ACTIONS_MAX_COST_USD = GITHUB_ACTIONS_LINUX_USD_PER_MINUTE * GITHUB_ACTIONS_MAX_JOB_MINUTES
COMBINED_PROFILE_MAX_USD = LIMIT_USD + GITHUB_ACTIONS_MAX_COST_USD
PROFILE = {"seed": 20261204, "batch_size": 16, "seq_len": 512, "warmup_steps": 10, "measured_steps": 50}
SOURCE_FILES = (
    ".github/workflows/genesis27m-profile.yml",
    "configs/models/genesis-27m.yaml",
    "infra/modal/plan.py",
    "infra/modal/genesis27m_plan.py",
    "infra/modal/genesis27m_profile.py",
    "pyproject.toml",
    "src/rina/architecture/config.py",
    "src/rina/architecture/dispatch.py",
    "src/rina/architecture/foundation.py",
    "src/rina/architecture/temporal.py",
    "src/rina/training/step.py",
    "scripts/genesis27m_accounting.py",
    "uv.lock",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_config() -> dict:
    return yaml.safe_load((ROOT / "configs/models/genesis-27m.yaml").read_text(encoding="utf-8"))


def source_digests() -> dict[str, str]:
    return {rel: sha256(ROOT / rel) for rel in SOURCE_FILES}


def source_sha256() -> str:
    payload = json.dumps(source_digests(), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def per_second_usd() -> Decimal:
    base = GPU_USD_PER_SECOND + CPU_CORES * CPU_USD_PER_CORE_SECOND + MEMORY_GIB * MEMORY_USD_PER_GIB_SECOND
    return base * REGION_MULTIPLIER


def expected_usd() -> Decimal:
    return per_second_usd() * ESTIMATED_SECONDS + EXTRA_INFRA_USD


def worst_case_usd() -> Decimal:
    return per_second_usd() * (TIMEOUT_SECONDS + STARTUP_TIMEOUT_SECONDS) + EXTRA_INFRA_USD


def plan_digest() -> str:
    plan = {
        "action": ACTION,
        "owner": OWNER,
        "model_config": model_config(),
        "model_config_sha256": sha256(ROOT / "configs/models/genesis-27m.yaml"),
        "profile": PROFILE,
        "gpu": GPU_ID_A100_80GB,
        "gpu_count": 1,
        "region": REGION,
        "cpu_cores": float(CPU_CORES),
        "memory_gib": float(MEMORY_GIB),
        "timeout_seconds": TIMEOUT_SECONDS,
        "startup_timeout_seconds": STARTUP_TIMEOUT_SECONDS,
        "retry_count": 0,
        "source_digests": source_digests(),
        "source_sha256": source_sha256(),
        "expected_usd": str(expected_usd().quantize(Decimal("0.0001"))),
        "worst_case_usd": str(worst_case_usd().quantize(Decimal("0.0001"))),
        "limit_usd": str(LIMIT_USD),
        "github_actions_max_job_minutes": GITHUB_ACTIONS_MAX_JOB_MINUTES,
        "github_actions_linux_usd_per_minute": str(GITHUB_ACTIONS_LINUX_USD_PER_MINUTE),
        "github_actions_max_cost_usd": str(GITHUB_ACTIONS_MAX_COST_USD.quantize(Decimal("0.0001"))),
        "combined_profile_maximum_cost_usd": str(COMBINED_PROFILE_MAX_USD.quantize(Decimal("0.0001"))),
    }
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def draft() -> dict:
    if worst_case_usd() > LIMIT_USD:
        raise ValueError("profile worst-case price exceeds its registered limit")
    return {
        "action": ACTION,
        "owner": OWNER,
        "approver": "",
        "signed_on": "",
        "tag": TAG,
        "plan_sha256": plan_digest(),
        "config_sha256": sha256(ROOT / "configs/models/genesis-27m.yaml"),
        "source_sha256": source_sha256(),
        "source_digests": source_digests(),
        "gpu": GPU_ID_A100_80GB,
        "gpu_count": 1,
        "region": REGION,
        "profile": PROFILE,
        "timeout_seconds": TIMEOUT_SECONDS,
        "startup_timeout_seconds": STARTUP_TIMEOUT_SECONDS,
        "retry_count": 0,
        "expected_cost_usd": str(expected_usd().quantize(Decimal("0.0001"))),
        "maximum_cost_usd": str(LIMIT_USD),
        "worst_case_cost_usd": str(worst_case_usd().quantize(Decimal("0.0001"))),
        "github_actions_max_job_minutes": GITHUB_ACTIONS_MAX_JOB_MINUTES,
        "github_actions_rate_usd_per_minute": str(GITHUB_ACTIONS_LINUX_USD_PER_MINUTE),
        "github_actions_max_cost_usd": str(GITHUB_ACTIONS_MAX_COST_USD.quantize(Decimal("0.0001"))),
        "combined_profile_maximum_cost_usd": str(COMBINED_PROFILE_MAX_USD.quantize(Decimal("0.0001"))),
        "cost_basis": {
            "a100_80gb_usd_per_second": str(GPU_USD_PER_SECOND),
            "cpu_usd_per_core_second": str(CPU_USD_PER_CORE_SECOND),
            "memory_usd_per_gib_second": str(MEMORY_USD_PER_GIB_SECOND),
            "broad_us_region_multiplier": str(REGION_MULTIPLIER),
            "extra_infrastructure_usd": str(EXTRA_INFRA_USD),
            "source": "https://modal.com/pricing and https://modal.com/docs/guide/region-selection, checked 2026-12-04",
            "github_actions_linux_usd_per_minute": str(GITHUB_ACTIONS_LINUX_USD_PER_MINUTE),
            "github_actions_source": (
                "https://docs.github.com/en/billing/concepts/product-billing/github-actions, checked 2026-12-04"
            ),
        },
        "implies_no_training_authorization": True,
        "measurements": [
            "instantiated parameter count vs exact analytical count",
            "FP32 loss and gradient finiteness at initialization",
            "median, p95, and end-to-end supervised tokens per second",
            "peak allocated and reserved A100 memory",
            "initial and final top-1 expert routing by recurrent loop",
            "actual recurrent state bytes for batch 16",
        ],
        "data_access": "none; random test tensors only; no corpus mounted",
        "checkpoint_writes": False,
        "weight_updates": "temporary profile updates only; all weights discarded",
        "termination": (
            "one A100-80GB, no retries; 10 warmup + 50 measured updates at batch 16 x sequence 512; hard 720 s "
            "function timeout plus 180 s startup timeout; abort on OOM, nonfinite loss/gradient, parameter mismatch, "
            "or region/GPU mismatch"
        ),
    }


def require_profile_approval(path: str | Path) -> dict:
    approval = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = draft()
    for key in (
        "action",
        "owner",
        "tag",
        "plan_sha256",
        "config_sha256",
        "source_sha256",
        "source_digests",
        "gpu",
        "gpu_count",
        "region",
        "profile",
        "timeout_seconds",
        "startup_timeout_seconds",
        "retry_count",
        "maximum_cost_usd",
        "implies_no_training_authorization",
        "expected_cost_usd",
        "worst_case_cost_usd",
        "github_actions_max_job_minutes",
        "github_actions_rate_usd_per_minute",
        "github_actions_max_cost_usd",
        "combined_profile_maximum_cost_usd",
    ):
        if approval.get(key) != expected[key]:
            raise PermissionError(f"profile approval does not bind the current {key}")
    if approval.get("approver") != OWNER or not approval.get("signed_on"):
        raise PermissionError("owner must sign this exact profile plan")
    if Decimal(str(approval.get("maximum_cost_usd"))) != LIMIT_USD:
        raise PermissionError("profile cost cap differs from the registered USD 0.90 limit")
    if worst_case_usd() > Decimal(str(approval["maximum_cost_usd"])):
        raise PermissionError("profile provider timeout exceeds the signed cost cap")
    return approval


def cost_report() -> dict:
    return {
        "per_second_usd_including_region": str(per_second_usd()),
        "expected_usd": str(expected_usd().quantize(Decimal("0.0001"))),
        "worst_case_usd": str(worst_case_usd().quantize(Decimal("0.0001"))),
        "maximum_cost_usd": str(LIMIT_USD),
        "plan_sha256": plan_digest(),
        "source_sha256": source_sha256(),
        "github_actions_max_cost_usd": str(GITHUB_ACTIONS_MAX_COST_USD.quantize(Decimal("0.0001"))),
        "combined_profile_maximum_cost_usd": str(COMBINED_PROFILE_MAX_USD.quantize(Decimal("0.0001"))),
    }
