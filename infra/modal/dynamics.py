"""Bounded F2 learning-dynamics experiment (<=100 updates) on one A100-80GB. Invoke as a module:

    modal run -m infra.modal.dynamics --authorization research/f2/dynamics-20261203/authorization.json

Runs four arms sequentially in ONE container (one startup): subset16-f1, full-f1, full-recurrent, full-dense.
Results (small text files) are returned and written under research/f2/dynamics-20261203/results/.
Checkpoints stay on the nz-checkpoints volume under rina-dynamics-20261203/<arm>/. The original first
checkpoint is only read (sha256 verified before and after) and never written.
"""

from __future__ import annotations

import hashlib
import json
import py_compile
import time
import traceback
from pathlib import Path

import modal
from infra.modal.plan import GPU_ID_A100_80GB, JobPlan, require_authorization

APP_NAME = "nightfall-zero-dynamics"
CONFIG_DIR = "configs/f2/dynamics-20261203"
RUNS = ("subset16-f1", "full-f1", "full-recurrent", "full-dense")
TIMEOUT_S = 900
STARTUP_TIMEOUT_S = 180
JOB_SPEND_STOP_USD = 0.55  # do not START another arm past this estimated compute spend
HOURLY_RATE_USD = 2.847456
SNAPSHOT_ID = "711252cc29045574b706f86d8a1df6052f6a1c4007901a328c82c3b3e947f1cf"
TOKENIZER_NAME = "tokenizer-bpe-final1"
FIRST_RUN_ID = "rina-genesis-smoke-20261203"
FIRST_CHECKPOINT_SHA256 = "9379d0cadf994904f627b559fdb334429f8c0f3e93288d56d1a5a3e33ce4d818"
OUTPUT_ROOT = "rina-dynamics-20261203"
RESULT_FILES = ("manifest.json", "metrics.jsonl", "generations.jsonl", "summary.json", "integrity.json")

# torch.use_deterministic_algorithms(True) on CUDA requires CUBLAS_WORKSPACE_CONFIG (same value as app.py).
IMAGE_ENV = {
    "NZ_IMAGE_VERSION": "2026-12-03.first-learning",
    "PYTHONHASHSEED": "0",
    "PYTHONPATH": "/repo/src:/repo",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}
DETERMINISTIC_CUBLAS = {":4096:8", ":16:8"}
RESULT_DIR = "research/f2/dynamics-20261203/results"

app = modal.App(APP_NAME, include_source=False)
_REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")

if modal.is_local():
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .uv_sync(str(_REPO), extras=["neural", "tokenizer"], frozen=True, extra_options="--no-install-project")
        .run_commands("rm -f /.uv/pyproject.toml /.uv/uv.lock")
        .env(IMAGE_ENV)
        .workdir("/repo")
    )
    for directory in ("src", "infra"):
        image = image.add_local_dir(_REPO / directory, f"/repo/{directory}")
    image = image.add_local_dir(_REPO / CONFIG_DIR, f"/repo/{CONFIG_DIR}")
else:
    image = modal.Image.debian_slim(python_version="3.11")

snapshots = modal.Volume.from_name("nz-snapshots")
tokenizers = modal.Volume.from_name("nz-tokenizers")
checkpoints = modal.Volume.from_name("nz-checkpoints")
VOLUMES = {"/vol/snapshots": snapshots, "/vol/tokenizers": tokenizers, "/vol/checkpoints": checkpoints}

PLAN = JobPlan(
    name="f2-learning-dynamics-100",
    kind="gpu",
    gpu=GPU_ID_A100_80GB,
    gpu_count=1,
    cpu_cores=2.0,
    memory_gib=8.0,
    est_duration_s=600,
    timeout_s=TIMEOUT_S,
    max_retries=0,
    est_extra_infra_usd=0.0,
    est_storage_gib=0.6,
    termination=(
        "no new arm after est. $0.55; per-arm 420 s / $0.30 engine guards; "
        "provider timeout 900 s; one A100-80GB; no retries"
    ),
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execution_sources(root: Path) -> dict[str, str]:
    """SHA-256 of every source file that determines the experiment (bound by the authorization)."""
    files = sorted((root / "src/rina/architecture").glob("*.py"))
    files += sorted((root / "src/rina/training").glob("*.py"))
    files += sorted((root / "src/rina/data/learning").glob("*.py"))
    files += [root / "infra/modal/dynamics.py", root / "infra/modal/plan.py"]
    return {str(f.relative_to(root)): _sha(f) for f in files}


def check_bindings(approval: dict, root: Path) -> list[str]:
    """Pure checks (no cloud call): owner, config digests, execution-source digests, per-arm config validity."""
    problems = []
    if approval.get("action") != "f2-dynamics" or approval.get("owner") != "Fernando Albornoz":
        problems.append("authorization is not an owner f2-dynamics approval")
    for name in RUNS:
        path = root / CONFIG_DIR / f"{name}.json"
        if approval["configs"].get(name) != _sha(path):
            problems.append(f"authorization does not bind config {name}")
        cfg = json.loads(path.read_text(encoding="utf-8"))
        if cfg["precision"] != "fp32" or cfg["tf32"] or cfg["accumulation"] != 1 or cfg["max_steps"] != 100:
            problems.append(f"config {name} violates the registered protocol")
    if approval.get("execution_sources") != execution_sources(root):
        problems.append("execution-source digests differ from the authorization")
    if IMAGE_ENV.get("CUBLAS_WORKSPACE_CONFIG") not in DETERMINISTIC_CUBLAS:
        problems.append("image does not set a deterministic CUBLAS_WORKSPACE_CONFIG")
    return problems


def preflight(authorization: str = "research/f2/dynamics-20261203/authorization.json") -> None:
    """CI preflight, no A100: plan/authorization binding, digests, config validity, syntax. Raises on any problem."""
    path = Path(authorization)
    require_authorization(PLAN, path)
    approval = json.loads(path.read_text(encoding="utf-8"))
    problems = check_bindings(approval, _REPO)
    for rel in execution_sources(_REPO):
        if rel.endswith(".py"):
            py_compile.compile(str(_REPO / rel), doraise=True, cfile=None)
    if problems:
        raise SystemExit("PREFLIGHT FAILED: " + "; ".join(problems))
    print("PREFLIGHT OK: plan", PLAN.digest(), "| arms", ", ".join(RUNS))


@app.function(
    image=image,
    gpu=GPU_ID_A100_80GB,
    cpu=(2.0, 2.0),
    memory=(8192, 8192),
    timeout=TIMEOUT_S,
    startup_timeout=STARTUP_TIMEOUT_S,
    scaledown_window=2,
    retries=0,
    max_containers=1,
    volumes=VOLUMES,
    block_network=True,
)
def dynamics_remote(authorization: dict) -> dict:
    job_start = time.monotonic()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing a CPU substitution")
    device = torch.cuda.get_device_properties(0)
    if "A100" not in device.name or device.total_memory < 75 * 2**30:
        raise RuntimeError(f"expected A100-80GB, got {device.name} with {device.total_memory} bytes")

    import os

    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in DETERMINISTIC_CUBLAS:
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG missing or not deterministic; refusing to run")
    if authorization.get("execution_sources") != execution_sources(Path("/repo")):
        raise PermissionError("remote execution sources differ from the signed binding")

    # Narrow canonical checks of the paths touched since the earlier validation (module import, syntax).
    for rel in ("training/engine.py", "training/step.py", "training/dynamics.py", "training/controls.py"):
        py_compile.compile(str(Path("/repo/src/rina") / rel), doraise=True, cfile="/tmp/pyc-check.pyc")  # noqa: S108
    import importlib

    for module in ("rina.training.engine", "rina.training.dynamics", "infra.modal.plan"):
        importlib.import_module(module)
    from rina.training.dynamics import run_dynamics

    snapshot = Path("/vol/snapshots") / SNAPSHOT_ID
    tokenizer = Path("/vol/tokenizers") / TOKENIZER_NAME
    first_checkpoint = Path("/vol/checkpoints") / FIRST_RUN_ID / "checkpoint.pt"
    out_root = Path("/vol/checkpoints") / OUTPUT_ROOT
    if _sha(first_checkpoint) != FIRST_CHECKPOINT_SHA256:
        raise RuntimeError("first checkpoint sha256 differs from the preserved value; aborting before any run")
    if out_root.exists():
        raise FileExistsError("output root already exists; choose a new one rather than overwrite")
    snapshot_sha = _sha(snapshot / "manifest.json")
    if authorization["snapshot"] != SNAPSHOT_ID or snapshot_sha != authorization["snapshot_manifest_sha256"]:
        raise PermissionError("remote snapshot differs from the signed binding")
    if _sha(tokenizer / "manifest.json") != authorization["tokenizer_manifest_sha256"]:
        raise PermissionError("remote tokenizer differs from the signed binding")
    auth_path = Path("/tmp/dynamics-authorization.json")  # noqa: S108
    auth_path.write_text(json.dumps(authorization, sort_keys=True) + "\n", encoding="utf-8")
    out_root.mkdir(parents=True)

    results: dict = {
        "runs": {},
        "gpu": device.name,
        "gpu_memory_bytes": device.total_memory,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "first_checkpoint_sha256_before": FIRST_CHECKPOINT_SHA256,
    }
    for name in RUNS:
        spent = (time.monotonic() - job_start) * HOURLY_RATE_USD / 3600
        if spent >= JOB_SPEND_STOP_USD:
            results["runs"][name] = {"status": "not_started", "reason": f"estimated spend {spent:.4f} USD"}
            continue
        started = time.monotonic()
        entry: dict = {}
        try:
            summary = run_dynamics(
                Path("/repo") / CONFIG_DIR / f"{name}.json", snapshot, tokenizer, out_root / name, auth_path
            )
            entry["status"] = "completed"
            entry["parameters"] = summary["parameters"]
            integrity = summary["integrity"]
            if not integrity["all_loadable_finite"] or not integrity["final_model_matches_live_state"]:
                entry["status"] = "integrity_violation"
        except BaseException as exc:  # record and continue; never mask
            entry["status"] = "failed"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["traceback"] = traceback.format_exc()
        entry["files"] = {
            f: (out_root / name / f).read_text(encoding="utf-8")
            for f in RESULT_FILES
            if (out_root / name / f).is_file()
        }
        entry["wall_seconds"] = time.monotonic() - started
        results["runs"][name] = entry
        torch.cuda.empty_cache()

    results["first_checkpoint_sha256_after"] = _sha(first_checkpoint)
    if results["first_checkpoint_sha256_after"] != FIRST_CHECKPOINT_SHA256:
        results["first_checkpoint_integrity_violation"] = True
    results["job_wall_seconds"] = time.monotonic() - job_start
    results["job_estimated_compute_usd_at_config_rate"] = results["job_wall_seconds"] * HOURLY_RATE_USD / 3600
    checkpoints.commit()
    return results


@app.local_entrypoint()
def launch(authorization: str) -> None:
    approval_path = Path(authorization)
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    require_authorization(PLAN, approval_path)
    problems = check_bindings(approval, _REPO)
    if problems:
        raise PermissionError("; ".join(problems))
    result = dynamics_remote.remote(approval)
    out_dir = _REPO / RESULT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, entry in result["runs"].items():
        run_dir = out_dir / name
        run_dir.mkdir(exist_ok=True)
        for file_name, text in (entry.pop("files", None) or {}).items():
            (run_dir / file_name).write_text(text, encoding="utf-8")
        (run_dir / "status.json").write_text(json.dumps(entry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "job.json").write_text(
        json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=2, sort_keys=True))
    statuses = {n: e.get("status") for n, e in result["runs"].items()}
    print(json.dumps(statuses, indent=2))
    # Evidence is already written above; now fail the workflow if anything required is not clean.
    bad = [n for n, st in statuses.items() if st != "completed"]
    if bad or result.get("first_checkpoint_integrity_violation"):
        raise SystemExit(
            f"EXPERIMENT NOT CLEAN: non-completed arms {bad}; "
            f"first-checkpoint violation={bool(result.get('first_checkpoint_integrity_violation'))}"
        )
