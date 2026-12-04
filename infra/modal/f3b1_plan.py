# ruff: noqa: E501
"""F3-B1 job plans, cost bounds and authorization binding. No cloud SDK, no torch. NOTHING here is authorized: the owner signs a file that binds these digests.

Two separately authorizable stages (two spend limits), so the cheap CPU stage can run before the GPU stage is even signed:

* ``preflight`` (action ``f3b1-preflight``, CPU only): tokenizes both frozen pools with the unchanged tokenizer, proves pool disjointness (identity, hash, duplicate
  audit), runs the exposure design, writes the arm configs + design + disjointness report to a NEW path of ``nz-eval``. It never touches a GPU.
* ``train_seed`` x3 + ``sampling`` (action ``f3b1-continuation``): one A100-80GB (region ``us``) job per seed (5 arms each, F3-A checkpoints read-only) and one
  inference-only nucleus-sampling job (the registered diagnostic, ``research/f3b/sampling-protocol.md``). Outputs go to a NEW volume path, never to an F3-A path.

Time estimates come from the measured F3-A loop wall (138.8-188.7 s per 1,000 updates incl. 12 evaluation points; ``research/f3a/analysis.json::throughput`` and
``results/*/status.json``) times the updates of the designed arms, plus setup; the sampling stage has NO measured figure (estimate flagged as such).
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path

from infra.modal.f3a_plan import ARMS as F3A_ARMS
from infra.modal.f3a_plan import OWNER, REGION, REGION_MULTIPLIER
from infra.modal.plan import GPU_ID_A100_80GB, JobPlan

APP_NAME = "nightfall-zero-f3b1"
ACTION_PREFLIGHT = "f3b1-preflight"
ACTION_TRAIN = "f3b1-continuation"
LIMIT_PREFLIGHT_USD = Decimal("0.50")
LIMIT_TRAIN_USD = Decimal("10.00")  # proposal; the owner may sign a lower or higher limit, the binding is exact
SEEDS = (20261210, 20261211, 20261212)
ARM_NAMES = ("c-mix", "c-old", "f-short", "f-spread", "f-restart")  # all five stay implemented and designed
ACTIVE_ARMS = (
    "c-mix",
    "c-old",
)  # amendment 1 (research/f3b1/amendment-1.md): only these run; f-short/f-spread/f-restart are deferred
F3A_CHECKPOINT_ROOT = "rina-f3a-20261210"
OUTPUT_ROOT_PREFIX = "rina-f3b1"  # + "-<tag>" chosen at authorization; always a NEW path (append-only)
EVAL_VOLUME = "nz-f3b1"  # new volume: all F3-B1 outputs; F3-A volumes are mounted read-only
PROTOCOL = "research/f3b1/protocol.md"
STORAGE_USD = (
    0.05  # four checkpoints x 5 arms x 3 seeds is ~22 MB each (5.6 M params + AdamW): < 0.5 GiB; reserve for one month
)

PREFLIGHT = JobPlan(
    name="f3b1-cpu-preflight-pools-disjointness-design",
    kind="cpu", gpu=None, gpu_count=0, cpu_cores=4.0, memory_gib=16.0, est_duration_s=900, timeout_s=1800, max_retries=0,
    est_extra_infra_usd=0.0, est_storage_gib=0.01,
    termination="provider timeout 1800 s; CPU only, never a GPU; reads the frozen snapshots/tokenizer read-only; writes only a new path of nz-f3b1; no network",
)  # fmt: skip
_TRAIN = dict(
    kind="gpu", gpu=GPU_ID_A100_80GB, gpu_count=1, cpu_cores=2.0, memory_gib=8.0, max_retries=0, est_extra_infra_usd=0.15, est_storage_gib=0.1,
)  # fmt: skip
TRAIN_SEED = {
    seed: JobPlan(
        name=f"f3b1-gpu-train-two-arms-seed-{seed}", est_duration_s=900, timeout_s=1500,
        termination="region us (broad, 1.15x); per-arm engine guards (wall and USD); no arm starts unless its estimated time fits before the internal deadline 1300 s; provider timeout 1500 s; one A100-80GB; no retries; network blocked; F3-A checkpoints/snapshots/tokenizer read-only",
        **_TRAIN,
    )
    for seed in SEEDS
}  # fmt: skip
SAMPLING = JobPlan(
    name="f3b1-gpu-nucleus-sampling-diagnostic", est_duration_s=1200, timeout_s=2100,
    termination="region us (broad, 1.15x); evaluation only (no optimizer, no backward, weights hashed before and after); T 0.8 top-p 0.95 no repetition penalty, seeds 20261301-05; per-checkpoint budget 300 s; internal deadline 1800 s; provider timeout 2100 s; one A100-80GB; no retries; network blocked",
    **_TRAIN,
)  # fmt: skip
PLANS = {"preflight": PREFLIGHT, **{f"train_{s}": p for s, p in TRAIN_SEED.items()}, "sampling": SAMPLING}
TRAIN_KEYS = tuple(k for k in PLANS if k != "preflight")


def _mult(plan: JobPlan) -> float:
    return REGION_MULTIPLIER if plan.kind == "gpu" else 1.0


def worst_case_usd(plan: JobPlan) -> float:
    return (plan.worst_case_usd() - plan.est_extra_infra_usd) * _mult(plan) + plan.est_extra_infra_usd


def expected_usd(plan: JobPlan) -> float:
    return (plan.expected_usd() - plan.est_extra_infra_usd) * _mult(plan) + plan.est_extra_infra_usd


def stage_keys(action: str) -> tuple[str, ...]:
    return ("preflight",) if action == ACTION_PREFLIGHT else TRAIN_KEYS


def stage_limit(action: str) -> Decimal:
    return LIMIT_PREFLIGHT_USD if action == ACTION_PREFLIGHT else LIMIT_TRAIN_USD


def stage_totals(action: str) -> dict[str, float]:
    keys = stage_keys(action)
    reserve = STORAGE_USD if action == ACTION_TRAIN else 0.0
    return {
        "expected_usd": round(sum(expected_usd(PLANS[k]) for k in keys) + reserve, 4),
        "worst_case_usd": round(sum(worst_case_usd(PLANS[k]) for k in keys) + reserve, 4),
    }


def plan_digests() -> dict[str, str]:
    return {key: plan.digest() for key, plan in PLANS.items()}


def budget_report() -> dict:
    out = {}
    for action in (ACTION_PREFLIGHT, ACTION_TRAIN):
        totals = stage_totals(action)
        out[action] = {**totals, "spend_limit_usd": str(stage_limit(action)), "headroom_at_worst_case_usd": round(float(stage_limit(action)) - totals["worst_case_usd"], 4), "jobs": {k: {"expected_usd": round(expected_usd(PLANS[k]), 4), "worst_case_usd": round(worst_case_usd(PLANS[k]), 4), "est_duration_s": PLANS[k].est_duration_s, "timeout_s": PLANS[k].timeout_s} for k in stage_keys(action)}}  # fmt: skip
    out["pricing"] = (
        "A100-80GB 0.000747 USD/s, CPU 0.0000131 USD/core/s, memory 0.00000222 USD/GiB/s (infra/modal/plan.py), region multiplier 1.15 on GPU jobs"
    )
    out["estimate_basis"] = (
        "measured F3-A: 138.8-188.7 s per 1,000 updates; arms of up to 2,000 updates; setup and pool tokenization estimated 240 s; sampling stage NOT measured"
    )
    return out


def require_plan_approval(action: str, key: str, approval: dict) -> None:
    plan = PLANS[key]
    plan.validate()
    if key not in stage_keys(action) or approval.get("action") != action or approval.get("owner") != OWNER:
        raise PermissionError(f"authorization is not an owner {action} approval for {key}")
    if not str(approval.get("approver", "")).strip() or not approval.get("signed_on"):
        raise PermissionError("authorization lacks an approver or a signature date")
    if (approval.get("plans") or {}).get(key) != plan.digest():
        raise PermissionError(f"authorization does not bind plan {key}")
    if Decimal(str(approval.get("spend_limit_usd"))) != stage_limit(action):
        raise PermissionError(f"authorization spend limit differs from the registered USD {stage_limit(action)}")
    if Decimal(str(stage_totals(action)["worst_case_usd"])) > stage_limit(action):
        raise PermissionError("the worst case of the registered stage exceeds the authorized limit")


def load_approval(path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PermissionError(f"no readable authorization: {exc}") from exc


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def execution_sources(root: Path) -> dict[str, str]:
    files = (
        sorted((root / "src/rina/architecture").glob("*.py"))
        + sorted((root / "src/rina/training").glob("*.py"))
        + sorted((root / "src/rina/data/learning").glob("*.py"))
    )
    files += [
        root / "infra/modal/f3b1.py",
        root / "infra/modal/f3b1_plan.py",
        root / "infra/modal/f3a_plan.py",
        root / "infra/modal/plan.py",
        root / PROTOCOL,
    ]
    return {str(f.relative_to(root)): sha256_file(f) for f in files}


def recorded_f3a(root: Path) -> dict[str, dict]:
    """Committed F3-A evidence per seed arm: checkpoint SHA-256 and final validation CE (research/f3a/results/<arm>/status.json) and supervised exposure."""
    out = {}
    for arm in F3A_ARMS:
        status = json.loads((root / "research/f3a/results" / arm / "status.json").read_text(encoding="utf-8"))
        summary = json.loads((root / "research/f3a/results" / arm / "summary.json").read_text(encoding="utf-8"))
        out[arm] = {
            "checkpoint_sha256": status["checkpoint_sha256"], "validation_ce_at_1000": status["validation_ce_by_step"]["1000"],
            "supervised_exposures": summary["exposure"]["supervised_target_exposures"],
        }  # fmt: skip
    return out


__all__ = ["REGION", "PLANS"]
