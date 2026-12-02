"""Cloud job planning, cost estimation and authorization. Imports no cloud SDK.

Prices were read from https://modal.com/pricing on 2026-12-02 and MUST be
re-verified before quoting costs. Estimates are not spending caps.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

PRICING_SOURCE = "https://modal.com/pricing"
PRICING_VERIFIED_ON = "2026-12-02"
USD_PER_GPU_SECOND = {"A100-80GB": 0.000747}  # Nvidia A100, 80 GB
USD_PER_CPU_CORE_SECOND = 0.0000131
USD_PER_GIB_SECOND = 0.00000222
GPU_ID_A100_80GB = "A100-80GB"  # identifier from https://modal.com/docs/guide/gpu


class PlanError(ValueError):
    pass


@dataclass(frozen=True)
class JobPlan:
    name: str
    kind: str  # "cpu" | "gpu"
    gpu: str | None
    gpu_count: int
    cpu_cores: float
    memory_gib: float
    est_duration_s: int
    timeout_s: int
    max_retries: int
    est_extra_infra_usd: float
    est_storage_gib: float
    termination: str

    def validate(self) -> None:
        if self.kind not in {"cpu", "gpu"}:
            raise PlanError("kind must be 'cpu' or 'gpu'")
        if self.kind == "cpu" and (self.gpu or self.gpu_count):
            raise PlanError("a CPU-only task must not request a GPU")
        if self.kind == "gpu" and (self.gpu != GPU_ID_A100_80GB or self.gpu_count != 1):
            raise PlanError(f"GPU jobs require exactly one {GPU_ID_A100_80GB}; no silent substitution")
        if not 0 < self.est_duration_s <= self.timeout_s:
            raise PlanError("require 0 < est_duration_s <= timeout_s")
        if not 0 <= self.max_retries <= 3:
            raise PlanError("max_retries must be within 0..3")
        if not self.termination.strip():
            raise PlanError("termination conditions are required")

    def worst_case_usd(self) -> float:
        per_s = self.cpu_cores * USD_PER_CPU_CORE_SECOND + self.memory_gib * USD_PER_GIB_SECOND
        if self.kind == "gpu":
            per_s += self.gpu_count * USD_PER_GPU_SECOND[self.gpu or ""]
        return per_s * self.timeout_s * (1 + self.max_retries) + self.est_extra_infra_usd

    def expected_usd(self) -> float:
        per_s = self.cpu_cores * USD_PER_CPU_CORE_SECOND + self.memory_gib * USD_PER_GIB_SECOND
        if self.kind == "gpu":
            per_s += self.gpu_count * USD_PER_GPU_SECOND[self.gpu or ""]
        return per_s * self.est_duration_s + self.est_extra_infra_usd

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    def report(self) -> str:
        self.validate()
        return json.dumps(
            {
                **asdict(self),
                "plan_sha256": self.digest(),
                "expected_usd": round(self.expected_usd(), 4),
                "worst_case_usd": round(self.worst_case_usd(), 4),
                "pricing_source": PRICING_SOURCE,
                "pricing_verified_on": PRICING_VERIFIED_ON,
                "note": "estimate only; not a spending cap; re-verify pricing",
                "dry_run": True,
            },
            indent=2,
        )


def require_authorization(plan: JobPlan, approval_file: Path) -> None:
    """Raise unless the project owner recorded approval of exactly this plan."""
    plan.validate()
    try:
        a = json.loads(Path(approval_file).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PermissionError(f"no readable authorization: {exc}") from exc
    if a.get("plan_sha256") != plan.digest() or not str(a.get("approver", "")).strip():
        raise PermissionError("authorization does not match this plan or lacks an approver")
