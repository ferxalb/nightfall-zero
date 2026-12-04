"""A0-deep (First Intelligence, Objective 2) job plan, cost envelope and authorization check. Imports no cloud SDK.

ONE job, ``gpu_a0_deep``, on ONE A100-80GB: profiling of throwaway random-init models with ``torch.randint`` test
tensors (body: infra/modal/a0_deep.py). No data, no snapshot, no tokenizer, no checkpoint; it trains nothing and
implies no training authorization. Envelope: the existing A0 limit USD 1.00 (research/f5/make_a0_draft.py), which
must cover the worst case: provider timeout x (1 + retries) x the per-second list prices of plan.py + the labelled
image-build allowance (this job ships its own image: the shared one plus ``gcc`` for the Triton launcher that
torch.compile needs; image build cost is not measured, hence the allowance).
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from infra.modal.plan import (
    GPU_ID_A100_80GB,
    USD_PER_CPU_CORE_SECOND,
    USD_PER_GIB_SECOND,
    USD_PER_GPU_SECOND,
    JobPlan,
    require_authorization,
)

JOB = "gpu_a0_deep"
ACTION = "gpu-a0-deep"
OWNER = "Fernando Albornoz"
A0_LIMIT_USD = Decimal("1.00")
IMAGE_BUILD_ALLOWANCE_USD = 0.25  # same labelled, unmeasured allowance as infra/modal/jobs.py
INTERNAL_BUDGET_S = 700  # arms start only while the remaining budget covers their reserve (a0_deep.RESERVE_S)
HARD_DEADLINE_S = 760  # per-arm alarm: no arm may run past this, so the record is returned before the timeout

PLAN = JobPlan(
    "gpu-a0-deep",
    "gpu",
    GPU_ID_A100_80GB,
    1,
    4.0,  # Inductor/Triton compile workers (torch.compile arms); 2 cores in the training containers
    24.0,
    600,
    840,
    0,
    IMAGE_BUILD_ALLOWANCE_USD,
    0.0,
    "SEPARATE A0 authorization, implies NO training: infra.modal.a0_deep.run on cuda; throwaway random-init "
    "models, torch.randint test tensors, no data, no snapshot, no checkpoint, nothing kept but the returned JSON; "
    "arms start only within a 700 s internal budget, a per-arm alarm stops any arm at 760 s, failed/OOM/timed-out "
    "arms are recorded, never retried; 60 GiB allocator cap; hard timeout 840 s; no retries",
)

# Rate used for USD per 1B training tokens: the training container shape of the F-series jobs (A100-80GB + 2 cores +
# 16 GiB), list prices of plan.py. GPU-only is reported too. Estimates from list prices, not billed amounts.
TRAIN_CONTAINER = {"gpu": GPU_ID_A100_80GB, "cpu_cores": 2.0, "memory_gib": 16.0}


def train_usd_per_second() -> dict:
    gpu = USD_PER_GPU_SECOND[GPU_ID_A100_80GB]
    host = TRAIN_CONTAINER["cpu_cores"] * USD_PER_CPU_CORE_SECOND + TRAIN_CONTAINER["memory_gib"] * USD_PER_GIB_SECOND
    return {"gpu_only": gpu, "container": gpu + host}


def envelope() -> dict:
    PLAN.validate()
    worst = Decimal(str(round(PLAN.worst_case_usd(), 4)))
    return {
        "plan_sha256": PLAN.digest(),
        "expected_usd": round(PLAN.expected_usd(), 4),
        "worst_case_usd": float(worst),
        "a0_limit_usd": str(A0_LIMIT_USD),
        "within_limit": worst <= A0_LIMIT_USD,
    }


def require_plan_approval(approval_file: Path, source_tree_sha256: str) -> dict:
    """Raise unless an owner-SIGNED copy of the draft binds this plan, this action, this source tree and a limit that
    covers the worst case. Returns the approval."""
    import json

    require_authorization(PLAN, Path(approval_file))  # plan digest + non-empty approver
    a = json.loads(Path(approval_file).read_text(encoding="utf-8"))
    if a.get("action") != ACTION or a.get("owner") != OWNER:
        raise PermissionError("authorization is not an owner gpu-a0-deep approval")
    if not str(a.get("signed_on", "")).strip():
        raise PermissionError("authorization is not signed (signed_on empty)")
    if a.get("source_tree_sha256") != source_tree_sha256:
        raise PermissionError(
            f"source tree {source_tree_sha256} differs from the approved {a.get('source_tree_sha256')}"
        )
    if Decimal(str(a.get("a0_limit_usd"))) != A0_LIMIT_USD:
        raise PermissionError("authorization limit differs from the registered A0 limit USD 1.00")
    if Decimal(str(round(PLAN.worst_case_usd(), 4))) > A0_LIMIT_USD:
        raise PermissionError("worst case above the A0 limit")
    if a.get("implies_no_training_authorization") is not True:
        raise PermissionError("authorization must state that it implies no training authorization")
    return a
