"""Cost and owner authorization for separately bounded A100 profiling tasks."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from pathlib import Path

from infra.modal.plan import GPU_ID_A100_80GB, JobPlan, require_authorization

TASKS = {
    "fp32": "F1/fp32/engine",
    "tf32": "F1/tf32",
    "bf16-selective": "F1/bf16sel",
    "fused-loss": "F1/fp32/fused-adamw+chunked-ce",
    "wy32": "F1/fp32/chunk_wy-C32-grouped",
    "compile": "F1/fp32/compile",
}
OWNER = "Fernando Albornoz"
ACTION = "ignition-profile"
LIMIT_USD = Decimal("1.00")
VOLUME_NAME = "nz-ignition-profile"
STARTUP_TIMEOUT_S = 180
PLAN = JobPlan(
    ACTION,
    "gpu",
    GPU_ID_A100_80GB,
    1,
    4.0,
    24.0,
    40,
    120,
    0,
    0.25,
    0.01,
    "One independently timed Modal call per selected task. At most six distinct tasks, 120s each, no retries. "
    "Commit each completed measurement stage to private volume. Disposable random fixtures only.",
)


def estimate_worst_case(tasks: list[str]) -> Decimal:
    if not tasks or len(tasks) != len(set(tasks)) or any(task not in TASKS for task in tasks):
        raise ValueError("select one or more distinct registered profiling tasks")
    image_allowance = Decimal(str(PLAN.est_extra_infra_usd))
    call = Decimal(str(round(PLAN.worst_case_usd() - PLAN.est_extra_infra_usd, 8)))
    return image_allowance + len(tasks) * call


def require_plan_approval(path: Path, source_sha: str, campaign: str) -> list[str]:
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{1,63}", campaign) is None:
        raise ValueError("invalid profiling campaign identifier")
    require_authorization(PLAN, path)
    approval = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "action": ACTION,
        "owner": OWNER,
        "approver": OWNER,
        "source_tree_sha256": source_sha,
        "campaign": campaign,
        "implies_no_training_authorization": True,
    }
    if any(approval.get(k) != v for k, v in required.items()) or not str(approval.get("signed_on", "")).strip():
        raise PermissionError("owner authorization must bind this campaign, exact source, and profiling action")
    tasks = approval.get("tasks")
    if not isinstance(tasks, list) or any(not isinstance(task, str) for task in tasks):
        raise PermissionError("authorization must list approved profiling tasks")
    if (
        estimate_worst_case(tasks) > Decimal(str(approval.get("limit_usd", "0")))
        or Decimal(str(approval.get("limit_usd", "0"))) > LIMIT_USD
    ):
        raise PermissionError("authorized limit must cover the selected tasks and stay within USD 1.00")
    return tasks
