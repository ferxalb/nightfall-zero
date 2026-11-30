"""Modal app definition. Defining this module launches nothing.

Run only with explicit owner authorization (see runbook):
    modal run infra/modal/app.py::plan_cpu          # local, dry-run only
    modal run infra/modal/app.py::storage_inventory --authorization <file>
GPU work is gated the same way. No secrets are attached; experimental code gets
no network (block_network=True) and no credentials.
"""

from __future__ import annotations

from pathlib import Path

import modal
from infra.modal.plan import GPU_ID_A100_80GB, JobPlan, require_authorization
from infra.modal.storage import VOLUME_CATEGORIES, inventory

APP_NAME = "nightfall-zero"
IMAGE_VERSION = "2026-11-30.1"  # bump on any image change; recorded in experiment manifests

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("pyarrow>=15", "pydantic>=2", "pyyaml>=6", "torch>=2.5,<3")
    .env({"NZ_IMAGE_VERSION": IMAGE_VERSION, "PYTHONHASHSEED": "0"})
    .add_local_python_source("rina", "infra")
)

# One Volume per storage category; the training job gets only snapshots/tokenizers/checkpoints/metrics.
volumes = {cat: modal.Volume.from_name(f"nz-{cat}", create_if_missing=True) for cat in VOLUME_CATEGORIES}
MOUNT = "/vol"
TRAIN_VOLUMES = {f"{MOUNT}/{c}": volumes[c] for c in ("snapshots", "tokenizers", "checkpoints", "metrics")}
ALL_VOLUMES = {f"{MOUNT}/{c}": v for c, v in volumes.items()}

CPU_PLAN = JobPlan(
    "storage-inventory",
    "cpu",
    None,
    0,
    1.0,
    2.0,
    120,
    300,
    1,
    0.0,
    0.0,
    "completes after one directory walk; hard timeout 300 s",
)
GPU_PLAN = JobPlan(
    "gpu-hardware-check",
    "gpu",
    GPU_ID_A100_80GB,
    1,
    2.0,
    8.0,
    60,
    300,
    0,
    0.0,
    0.0,
    "prints device properties and exits; hard timeout 300 s; no retries",
)


@app.function(
    image=image, cpu=1.0, memory=2048, timeout=CPU_PLAN.timeout_s, retries=1, max_containers=1, volumes=ALL_VOLUMES
)
def storage_inventory_remote(limit_bytes: int | None) -> dict:
    for v in volumes.values():
        v.reload()  # see latest committed state
    usages, problems = inventory(Path(MOUNT), limit_bytes)
    return {"usage": [u.__dict__ for u in usages], "problems": problems}


@app.function(
    image=image,
    gpu=GPU_ID_A100_80GB,
    cpu=2.0,
    memory=8192,
    timeout=GPU_PLAN.timeout_s,
    retries=0,
    max_containers=1,
    volumes=TRAIN_VOLUMES,
    block_network=True,
)
def gpu_hardware_check() -> dict:
    import torch

    p = torch.cuda.get_device_properties(0)
    return {
        "name": p.name,
        "memory_bytes": p.total_memory,
        "bf16": torch.cuda.is_bf16_supported(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


@app.local_entrypoint()
def plan_cpu() -> None:
    """Dry run: prints the cost plan; performs no remote computation."""
    print(CPU_PLAN.report())


@app.local_entrypoint()
def plan_gpu() -> None:
    """Dry run: prints the cost plan; performs no remote computation."""
    print(GPU_PLAN.report())


@app.local_entrypoint()
def storage_inventory(authorization: str, limit_gib: float | None = None) -> None:
    require_authorization(CPU_PLAN, Path(authorization))
    limit = int(limit_gib * 2**30) if limit_gib is not None else None
    print(storage_inventory_remote.remote(limit))


@app.local_entrypoint()
def gpu_check(authorization: str) -> None:
    require_authorization(GPU_PLAN, Path(authorization))
    print(gpu_hardware_check.remote())
