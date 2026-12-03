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
from infra.modal import checks, opt05
from infra.modal.jobs import JOBS
from infra.modal.plan import GPU_ID_A100_80GB, JobPlan, require_authorization
from infra.modal.storage import VOLUME_CATEGORIES, inventory

APP_NAME = "nightfall-zero"
IMAGE_VERSION = "2026-12-01.1"  # bump on any image change; recorded in experiment manifests

STARTUP_TIMEOUT_S = 180
THRESHOLDS_REL = "research/foundation/bf16_thresholds.json"

app = modal.App(APP_NAME)

# Built from uv.lock (frozen): the lockfile, not a pip range, determines every package version.
# First build succeeded 2026-12-01 (a container started from it); no job has completed yet.
_REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")
if modal.is_local():
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .uv_sync(str(_REPO), extras=["neural", "dev"], frozen=True, extra_options="--no-install-project")
        .env({"NZ_IMAGE_VERSION": IMAGE_VERSION, "PYTHONHASHSEED": "0", "PYTHONPATH": "/repo/src:/repo"})
        .add_local_python_source("rina", "infra")
        .add_local_dir(str(_REPO / "tests"), "/repo/tests")
        .add_local_file(str(_REPO / "pyproject.toml"), "/repo/pyproject.toml")
        .add_local_dir(str(_REPO / "src"), "/repo/src")
        .add_local_dir(str(_REPO / "infra"), "/repo/infra")
        .add_local_file(str(_REPO / "data/registry/sources.yaml"), "/repo/data/registry/sources.yaml")
        # Files the neural tests and validation jobs read at run time (checked by tests/unit/test_infra_jobs.py).
        .add_local_file(str(_REPO / "uv.lock"), "/repo/uv.lock")
        .add_local_file(str(_REPO / "configs/models/foundation.yaml"), "/repo/configs/models/foundation.yaml")
        .add_local_file(str(_REPO / "research/foundation/accounting.py"), "/repo/research/foundation/accounting.py")
        .add_local_file(str(_REPO / "research/foundation/init_report.py"), "/repo/research/foundation/init_report.py")
    )
    if (_REPO / THRESHOLDS_REL).exists():  # exists only after a recorded calibration
        image = image.add_local_file(str(_REPO / THRESHOLDS_REL), f"/repo/{THRESHOLDS_REL}")
else:  # inside the container this module is imported as /root/app.py; the image is already built
    image = modal.Image.debian_slim(python_version="3.11")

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


# ---- M01.3 validation jobs: each independently gated; none trains anything -------------------------------------
scratch = modal.Volume.from_name("nz-scratch", create_if_missing=True)


def _fn(job: str, **extra):
    plan = JOBS[job]
    kw = dict(
        image=image,
        cpu=plan.cpu_cores,
        memory=int(plan.memory_gib * 1024),
        timeout=plan.timeout_s,
        startup_timeout=STARTUP_TIMEOUT_S,  # bounds container start/import; the first attempt hung on a startup error
        retries=plan.max_retries,
        max_containers=1,
        block_network=True,
    )
    if plan.kind == "gpu":
        kw["gpu"] = plan.gpu
    kw.update(extra)
    return app.function(**kw)


@_fn("cpu_env_verify")
def cpu_env_verify_remote() -> dict:
    rep = checks.env_report()
    missing = [k for k, v in rep["packages"].items() if v is None]
    if missing or rep["machine"] != "x86_64":
        raise RuntimeError(f"environment mismatch: {rep}")
    return checks.plain(rep)


@_fn("cpu_test_suite")
def cpu_test_suite_remote(expected_source_sha256: str | None = None) -> dict:
    return checks.plain(checks.neural_suite(Path("/repo"), expected_source_sha256))


@_fn("volume_integrity", volumes={"/scratch": scratch})
def volume_write_remote(run_id: str) -> dict:
    out = checks.volume_roundtrip(Path("/scratch"), run_id)
    scratch.commit()
    return out


@_fn("volume_integrity", volumes={"/scratch": scratch})
def volume_verify_remote(run_id: str, sha256: str) -> dict:
    scratch.reload()
    return checks.volume_verify(Path("/scratch"), run_id, sha256)


@_fn("gpu_hardware")
def gpu_hardware_remote(expected_source_sha256: str | None = None) -> dict:
    src = checks.verify_source(Path("/repo"), expected_source_sha256)
    return {"source_tree": src, "result": checks.plain(checks.gpu_hardware())}


@_fn("gpu_bf16")
def gpu_bf16_remote() -> dict:
    return checks.plain(checks.bf16_check())


@_fn("gpu_cell_fwd_bwd")
def gpu_cell_remote() -> dict:
    return checks.plain([checks.cell_check("cuda", "fp32"), checks.cell_check("cuda", "bf16")])


@_fn("gpu_foundation_parity")
def gpu_foundation_parity_remote(expected_source_sha256: str | None = None) -> dict:
    src = checks.verify_source(Path("/repo"), expected_source_sha256)
    hw = checks.plain(checks.gpu_hardware())  # fails fast if this is not an A100-80GB
    return {"source_tree": src, "hardware": hw, "result": checks.plain(checks.foundation_parity("cuda"))}


@_fn("gpu_bf16_calibration")
def gpu_bf16_calibration_remote(expected_source_sha256: str | None = None) -> dict:
    src = checks.verify_source(Path("/repo"), expected_source_sha256)
    hw = checks.plain(checks.gpu_hardware())
    return {"source_tree": src, "hardware": hw, "result": checks.plain(checks.bf16_calibration("cuda"))}


@_fn("gpu_bf16_acceptance")
def gpu_bf16_acceptance_remote(expected_source_sha256: str | None = None) -> dict:
    src = checks.verify_source(Path("/repo"), expected_source_sha256)
    hw = checks.plain(checks.gpu_hardware())
    result = checks.bf16_acceptance(Path("/repo") / THRESHOLDS_REL, "cuda")
    return {"source_tree": src, "hardware": hw, "result": checks.plain(result)}


@_fn("gpu_fp32_profile")
def gpu_fp32_profile_remote(expected_source_sha256: str | None = None) -> dict:
    src = checks.verify_source(Path("/repo"), expected_source_sha256)
    hw = checks.plain(checks.gpu_hardware())
    return {"source_tree": src, "hardware": hw, "result": checks.plain(checks.fp32_profile("cuda"))}


@_fn("gpu_fp32_optimizer_step")
def gpu_fp32_optimizer_step_remote(expected_source_sha256: str | None = None) -> dict:
    src = checks.verify_source(Path("/repo"), expected_source_sha256)
    hw = checks.plain(checks.gpu_hardware())
    return {"source_tree": src, "hardware": hw, "result": checks.plain(checks.fp32_optimizer_step_profile("cuda"))}


@_fn("gpu_opt_parity")
def gpu_opt_parity_remote(expected_source_sha256: str | None = None) -> dict:
    src = checks.verify_source(Path("/repo"), expected_source_sha256)
    hw = checks.plain(checks.gpu_hardware())
    return {"source_tree": src, "hardware": hw, "result": checks.plain(checks.optimized_parity("cuda"))}


@_fn("gpu_fp32_sweep")
def gpu_fp32_sweep_remote(expected_source_sha256: str | None = None) -> dict:
    src = checks.verify_source(Path("/repo"), expected_source_sha256)
    hw = checks.plain(checks.gpu_hardware())
    return {"source_tree": src, "hardware": hw, "result": checks.plain(checks.fp32_sweep("cuda"))}


@_fn("gpu_opt05_parity")
def gpu_opt05_parity_remote(expected_source_sha256: str | None = None) -> dict:
    src = checks.verify_source(Path("/repo"), expected_source_sha256)
    hw = checks.plain(checks.gpu_hardware())
    return {"source_tree": src, "hardware": hw, "result": checks.plain(opt05.opt05_parity("cuda"))}


@_fn("gpu_exec_matrix")
def gpu_exec_matrix_remote(expected_source_sha256: str | None = None) -> dict:
    src = checks.verify_source(Path("/repo"), expected_source_sha256)
    hw = checks.plain(checks.gpu_hardware())
    return {"source_tree": src, "hardware": hw, "result": checks.plain(opt05.exec_matrix("cuda"))}


@_fn("gpu_train_step")
def gpu_train_step_remote(expected_source_sha256: str | None = None) -> dict:
    src = checks.verify_source(Path("/repo"), expected_source_sha256)
    hw = checks.plain(checks.gpu_hardware())
    return {"source_tree": src, "hardware": hw, "result": checks.plain(opt05.train_step_validation("cuda"))}


@app.local_entrypoint()
def plan_all() -> None:
    """Dry run: prints every job plan and cost; performs no remote computation."""
    for plan in JOBS.values():
        print(plan.report())


@app.local_entrypoint()
def run_job(job: str, authorization: str) -> None:
    """Run ONE validation job after `require_authorization` accepts an owner-signed approval of its exact plan."""
    plan = JOBS[job]
    require_authorization(plan, Path(authorization))
    if job == "cpu_env_verify":
        print(cpu_env_verify_remote.remote())
    elif job == "cpu_test_suite":
        import json

        local = checks.source_digest(_REPO)
        approved = json.loads(Path(authorization).read_text()).get("source_tree_sha256")
        if approved is not None and approved != local["sha256"]:
            raise PermissionError(f"source tree {local['sha256']} differs from the approved {approved}")
        result = cpu_test_suite_remote.remote(local["sha256"])
        assert result["source_tree"]["sha256"] == local["sha256"]  # noqa: S101
        print(json.dumps(result, indent=2))
    elif job == "volume_integrity":
        from uuid import uuid4

        run_id = uuid4().hex
        w = volume_write_remote.remote(run_id)
        print(w, volume_verify_remote.remote(run_id, w["sha256"]))
    elif job in (
        "gpu_hardware",
        "gpu_foundation_parity",
        "gpu_bf16_calibration",
        "gpu_bf16_acceptance",
        "gpu_fp32_profile",
        "gpu_fp32_optimizer_step",
        "gpu_opt_parity",
        "gpu_fp32_sweep",
        "gpu_opt05_parity",
        "gpu_exec_matrix",
        "gpu_train_step",
    ):
        import json

        local = checks.source_digest(_REPO)
        approved = json.loads(Path(authorization).read_text()).get("source_tree_sha256")
        if approved is not None and approved != local["sha256"]:
            raise PermissionError(f"source tree {local['sha256']} differs from the approved {approved}")
        fn = {
            "gpu_hardware": gpu_hardware_remote,
            "gpu_foundation_parity": gpu_foundation_parity_remote,
            "gpu_bf16_calibration": gpu_bf16_calibration_remote,
            "gpu_bf16_acceptance": gpu_bf16_acceptance_remote,
            "gpu_fp32_profile": gpu_fp32_profile_remote,
            "gpu_fp32_optimizer_step": gpu_fp32_optimizer_step_remote,
            "gpu_opt_parity": gpu_opt_parity_remote,
            "gpu_fp32_sweep": gpu_fp32_sweep_remote,
            "gpu_opt05_parity": gpu_opt05_parity_remote,
            "gpu_exec_matrix": gpu_exec_matrix_remote,
            "gpu_train_step": gpu_train_step_remote,
        }[job]
        out = fn.remote(local["sha256"])
        assert out["source_tree"]["sha256"] == local["sha256"]  # noqa: S101
        print("RESULT_JSON_BEGIN")
        print(json.dumps(out, indent=2))
        print("RESULT_JSON_END")
    elif job == "gpu_bf16":
        print(gpu_bf16_remote.remote())
    elif job == "gpu_cell_fwd_bwd":
        print(gpu_cell_remote.remote())
