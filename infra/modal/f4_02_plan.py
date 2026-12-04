# ruff: noqa: E501
"""F4-02 (elastic continual learning, research/f4/f4-02-preregistration.md): bounded GPU plan. Three jobs (one per F3-A seed), A100-80GB, region us, no retries, network blocked.

NOTHING here is authorized: the owner signs a file that binds these digests. The per-job duration (600 s) is an ESTIMATE, not a measurement: F4-01 measured a4 (300 global updates with
replay) at 62 s of training, and the four F4-02 arms train about 300 + 300 + 321 + 513 (x 0.625 cost) updates; add one validation + train-probe evaluation, routing-by-domain and diagnostics every 30
updates, four gradient-interference passes every 30 global updates, four checkpoint writes + reloads and the 17-epoch stream fill of the growth phase. The provider timeout (1200 s) bounds the worst case."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from infra.modal.f3a_plan import OWNER, REGION, REGION_MULTIPLIER, expected_usd, worst_case_usd
from infra.modal.f3b1_plan import F3A_CHECKPOINT_ROOT, SEEDS, recorded_f3a, sha256_file
from infra.modal.plan import GPU_ID_A100_80GB, JobPlan
from rina.training.f4_02_criteria import thresholds_digest

ACTION = "f4-02-elastic-continual-learning"
LIMIT_USD = Decimal(
    "3.50"
)  # PROPOSAL for F4-02 alone (worst case 3 x USD 1.13 = 3.39); the owner may sign a different limit only by changing this file (the binding is exact)
CUMULATIVE_LIMIT_USD = Decimal(
    "7.00"
)  # owner proposal 2026-12-04 (raised from 6.00; F4-02 individual limit unchanged at 3.50): prior spend of this line of work + pending CPU suite, F4-01 publication and A100 growth gate + F4-02 worst case
PRIOR_SPEND_BASIS_USD = Decimal(
    "2.30"
)  # Modal billing report (research/f4/results/billing.json): H1 0.624 + H1b 0.353 + H1c 0.375 + F4-01 0.938 + CPU validation 0.009 = 2.299
VOLUME = "nz-h1"  # existing volume; F4-02 writes only a NEW path (rina-f4-02-<tag>), earlier evidence is not touched
OUTPUT_PREFIX = "rina-f4-02"
F4_01_REFERENCES = tuple(
    f"research/f4/results/s{seed}/f4-01-result.json" for seed in SEEDS
)  # F4-01 a4 evaluations that arm 1 must reproduce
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
    "src/rina/training/f4_02.py",
    "src/rina/training/f4_02_criteria.py",
    "src/rina/training/h1.py",
    "src/rina/training/h1b.py",
    "src/rina/training/h1c.py",
    "src/rina/training/step.py",
    "infra/modal/f4_02.py",
    "infra/modal/f4_02_plan.py",
    *F4_01_REFERENCES,
    *(f"research/f3a/results/f1-s{seed}/summary.json" for seed in SEEDS),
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
        name=f"f4-02-gpu-elastic-continual-learning-seed-{seed}", kind="gpu", gpu=GPU_ID_A100_80GB, gpu_count=1, cpu_cores=2.0, memory_gib=8.0, est_duration_s=600, timeout_s=1200, max_retries=0,
        est_extra_infra_usd=0.05, est_storage_gib=0.3,
        termination="region us (broad, 1.15x); provider timeout 1200 s; one A100-80GB; no retries; network blocked; F3-A checkpoints, snapshot and tokenizer read-only; writes only a NEW path on volume nz-h1 (4 arm checkpoints, ~0.2 GiB); arms cap at 800 updates",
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
        "prior_spend_basis_usd": str(PRIOR_SPEND_BASIS_USD),
        "basis": "A100-80GB 0.000747 USD/s x 1.15 region multiplier, CPU/memory per infra/modal/plan.py; worst case = every timeout hit; durations are ESTIMATES (nothing of F4-02 has run)",
    }  # fmt: skip


def execution_sources(root: Path) -> dict[str, str]:
    return {rel: sha256_file(root / rel) for rel in SOURCES}


def require_approval(approval_path, seed: int, root: Path) -> dict:
    """Owner-signed approval binding action, owner, this seed's plan digest, the exact F4-02 limit, the cumulative limit with the already-spent amount (incl. margin for delayed
    billing), source digests (code + the F4-01 reference results + the F3-A summaries), the pre-registered thresholds digest and the F3-A checkpoint record."""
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
        raise PermissionError("not an owner-signed f4-02 approval")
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
    if Decimal(str(a.get("prior_spend_usd_with_margin", "inf"))) < PRIOR_SPEND_BASIS_USD:
        raise PermissionError("the stated prior spend is below the billed amount")
    if a.get("thresholds_digest") != thresholds_digest():
        raise PermissionError("the authorization does not bind the pre-registered thresholds")
    if (
        a.get("execution_sources") != execution_sources(root)
        or a.get("f3a_checkpoint_sha256", {}).get(str(seed)) != recorded_f3a(root)[f"f1-s{seed}"]["checkpoint_sha256"]
    ):
        raise PermissionError("source digests or the F3-A checkpoint record differ from the authorization")
    return a
