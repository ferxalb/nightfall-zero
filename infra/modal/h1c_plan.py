# ruff: noqa: E501
"""H1c (recursive expert branching follow-up of H1b): bounded GPU plan. Three jobs (one per F3-A seed), A100-80GB, region us, no retries, network blocked.

The per-job duration (300 s) is an estimate from the measured H1/H1b jobs (224-256 s wall; here 3 x 300-update + 1 x 450-update child-only arms plus a few evaluations); it is NOT a measurement of H1c."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from infra.modal.f3a_plan import OWNER, REGION, REGION_MULTIPLIER, expected_usd, worst_case_usd
from infra.modal.f3b1_plan import F3A_CHECKPOINT_ROOT, SEEDS, recorded_f3a, sha256_file
from infra.modal.plan import GPU_ID_A100_80GB, JobPlan

ACTION = "h1c-recursive-expert-branching"
LIMIT_USD = Decimal("2.00")  # owner-signed for H1c alone
CUMULATIVE_LIMIT_USD = Decimal("4.50")  # H1 + H1c + any other spend of this line of work
VOLUME = "nz-h1"  # existing volume; H1c writes only a NEW path (rina-h1c-<tag>), H1 evidence is not touched
OUTPUT_PREFIX = "rina-h1c"
SOURCES = (
    "src/rina/architecture/growth.py",
    "src/rina/architecture/foundation.py",
    "src/rina/training/h1.py",
    "src/rina/training/h1b.py",
    "src/rina/training/h1c.py",
    "infra/modal/h1c.py",
    "infra/modal/h1c_plan.py",
)
__all__ = [
    "ACTION",
    "LIMIT_USD",
    "CUMULATIVE_LIMIT_USD",
    "OWNER",
    "REGION",
    "REGION_MULTIPLIER",
    "F3A_CHECKPOINT_ROOT",
    "SEEDS",
    "PLANS",
    "budget_report",
    "require_approval",
    "execution_sources",
]

PLANS = {
    seed: JobPlan(
        name=f"h1c-gpu-expert-branching-seed-{seed}", kind="gpu", gpu=GPU_ID_A100_80GB, gpu_count=1, cpu_cores=2.0, memory_gib=8.0, est_duration_s=300, timeout_s=600, max_retries=0,
        est_extra_infra_usd=0.05, est_storage_gib=0.01,
        termination="region us (broad, 1.15x); provider timeout 600 s; one A100-80GB; no retries; network blocked; F3-A checkpoints, snapshot and tokenizer read-only; writes only a NEW path on volume nz-h1",
    )
    for seed in SEEDS
}  # fmt: skip


def budget_report() -> dict:
    return {
        "jobs": {str(s): {"expected_usd": round(expected_usd(p), 4), "worst_case_usd": round(worst_case_usd(p), 4), "est_duration_s": p.est_duration_s, "timeout_s": p.timeout_s, "plan_sha256": p.digest()} for s, p in PLANS.items()},
        "expected_total_usd": round(sum(expected_usd(p) for p in PLANS.values()), 4),
        "worst_case_total_usd": round(sum(worst_case_usd(p) for p in PLANS.values()), 4),
        "limit_usd": str(LIMIT_USD),
        "cumulative_limit_usd": str(CUMULATIVE_LIMIT_USD),
        "basis": "A100-80GB 0.000747 USD/s x 1.15 region multiplier, CPU/memory per infra/modal/plan.py; worst case = every timeout hit",
    }  # fmt: skip


def execution_sources(root: Path) -> dict[str, str]:
    return {rel: sha256_file(root / rel) for rel in SOURCES}


def require_approval(approval_path, seed: int, root: Path) -> dict:
    """Owner-signed approval binding action, owner, this seed's plan digest, the exact H1c limit, the cumulative limit with the already-spent amount (incl. margin
    for delayed billing), source digests and the F3-A checkpoint record."""
    a = json.loads(Path(approval_path).read_text(encoding="utf-8"))
    plan = PLANS[seed]
    plan.validate()
    if (
        a.get("action") != ACTION
        or a.get("owner") != OWNER
        or not str(a.get("approver", "")).strip()
        or not a.get("signed_on")
        or not a.get("tag")
    ):
        raise PermissionError("not an owner-signed h1c approval")
    if (a.get("plans") or {}).get(str(seed)) != plan.digest():
        raise PermissionError("authorization does not bind this plan")
    worst = Decimal(str(budget_report()["worst_case_total_usd"]))
    if Decimal(str(a.get("spend_limit_usd"))) != LIMIT_USD or worst > LIMIT_USD:
        raise PermissionError("spend limit differs from the registered limit or the worst case exceeds it")
    if (
        Decimal(str(a.get("cumulative_limit_usd"))) != CUMULATIVE_LIMIT_USD
        or Decimal(str(a.get("prior_spend_usd_with_margin", "inf"))) + worst > CUMULATIVE_LIMIT_USD
    ):
        raise PermissionError(
            "cumulative limit differs from the registered limit or prior spend plus worst case exceeds it"
        )
    if (
        a.get("execution_sources") != execution_sources(root)
        or a.get("f3a_checkpoint_sha256", {}).get(str(seed)) != recorded_f3a(root)[f"f1-s{seed}"]["checkpoint_sha256"]
    ):
        raise PermissionError("source digests or the F3-A checkpoint record differ from the authorization")
    return a
