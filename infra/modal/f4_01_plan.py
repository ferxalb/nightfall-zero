# ruff: noqa: E501
"""F4-01 (utility-guided elastic MoE, research/f4/f4-01-preregistration.md): bounded GPU plan. Three jobs (one per F3-A seed), A100-80GB, region us, no retries, network blocked.

NOTHING here is authorized: the owner signs a file that binds these digests. The per-job duration (480 s) is an ESTIMATE, not a measurement: the measured H1c jobs ran 136-143 s for four 300-update
child-only arms (25-38 s each, evaluations included); F4-01 runs seven arms (one with an extra replay microbatch per update), more evaluation points, four arms with counterfactual probe
forwards (estimated 10-15% extra), routing diagnostics and seven checkpoint writes + reloads. The provider timeout (900 s) bounds the worst case."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from infra.modal.f3a_plan import OWNER, REGION, REGION_MULTIPLIER, expected_usd, worst_case_usd
from infra.modal.f3b1_plan import F3A_CHECKPOINT_ROOT, SEEDS, recorded_f3a, sha256_file
from infra.modal.plan import GPU_ID_A100_80GB, JobPlan
from rina.training.f4_01_criteria import thresholds_digest

ACTION = "f4-01-utility-guided-elastic-moe"
LIMIT_USD = Decimal(
    "3.00"
)  # PROPOSAL for F4-01 alone; the owner may sign a lower or higher limit, the binding is exact
CUMULATIVE_LIMIT_USD = Decimal(
    "5.00"
)  # proposal: H1 + H1b + H1c + F4-01 (prior spend below) + any other spend of this line of work
VOLUME = "nz-h1"  # existing volume; F4-01 writes only a NEW path (rina-f4-01-<tag>), earlier evidence is not touched
OUTPUT_PREFIX = "rina-f4-01"
SOURCES = (
    "src/rina/architecture/config.py",
    "src/rina/architecture/dispatch.py",
    "src/rina/architecture/foundation.py",
    "src/rina/architecture/growth.py",
    "src/rina/architecture/subrouter.py",
    "src/rina/architecture/temporal.py",
    "src/rina/architecture/topology.py",
    "src/rina/data/learning/fast.py",
    "src/rina/data/learning/packing.py",
    "src/rina/data/learning/tokenizer.py",
    "src/rina/training/engine.py",
    "src/rina/training/f3a.py",
    "src/rina/training/f4_01.py",
    "src/rina/training/f4_01_criteria.py",
    "src/rina/training/h1.py",
    "src/rina/training/h1b.py",
    "src/rina/training/h1c.py",
    "src/rina/training/step.py",
    "infra/modal/f4_01.py",
    "infra/modal/f4_01_plan.py",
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
        name=f"f4-01-gpu-utility-guided-elastic-moe-seed-{seed}", kind="gpu", gpu=GPU_ID_A100_80GB, gpu_count=1, cpu_cores=2.0, memory_gib=8.0, est_duration_s=480, timeout_s=900, max_retries=0,
        est_extra_infra_usd=0.05, est_storage_gib=0.2,
        termination="region us (broad, 1.15x); provider timeout 900 s; one A100-80GB; no retries; network blocked; F3-A checkpoints, snapshot and tokenizer read-only; writes only a NEW path on volume nz-h1 (7 arm checkpoints, ~0.1 GiB)",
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
    """Owner-signed approval binding action, owner, this seed's plan digest, the exact F4-01 limit, the cumulative limit with the already-spent amount (incl. margin
    for delayed billing), source digests, the pre-registered thresholds digest and the F3-A checkpoint record."""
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
        raise PermissionError("not an owner-signed f4-01 approval")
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
    if a.get("thresholds_digest") != thresholds_digest():
        raise PermissionError("the authorization does not bind the pre-registered thresholds")
    if (
        a.get("execution_sources") != execution_sources(root)
        or a.get("f3a_checkpoint_sha256", {}).get(str(seed)) != recorded_f3a(root)[f"f1-s{seed}"]["checkpoint_sha256"]
    ):
        raise PermissionError("source digests or the F3-A checkpoint record differ from the authorization")
    return a
