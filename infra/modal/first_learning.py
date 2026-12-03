"""One bounded, owner-authorized F2 real-data learning run on A100-80GB."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import modal

from infra.modal.plan import GPU_ID_A100_80GB, JobPlan, require_authorization

APP_NAME = "nightfall-zero-first-learning"
CONFIG_REL = "configs/f2/first-learning-20261203.json"
TIMEOUT_S = 2100
STARTUP_TIMEOUT_S = 180
SNAPSHOT_ID = "711252cc29045574b706f86d8a1df6052f6a1c4007901a328c82c3b3e947f1cf"
TOKENIZER_NAME = "tokenizer-bpe-final1"
RUN_ID = "rina-genesis-smoke-20261203"

app = modal.App(APP_NAME, include_source=False)
_REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")

if modal.is_local():
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .uv_sync(str(_REPO), extras=["neural", "tokenizer"], frozen=True,
                 extra_options="--no-install-project")
        .run_commands("rm -f /.uv/pyproject.toml /.uv/uv.lock")
        .env({"NZ_IMAGE_VERSION": "2026-12-03.first-learning",
              "PYTHONHASHSEED": "0", "PYTHONPATH": "/repo/src:/repo",
              "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2",
              "MKL_NUM_THREADS": "2"})
        .workdir("/repo")
    )
    for directory in ("src", "infra"):
        image = image.add_local_dir(_REPO / directory, f"/repo/{directory}")
    image = image.add_local_file(_REPO / CONFIG_REL, f"/repo/{CONFIG_REL}")
else:
    image = modal.Image.debian_slim(python_version="3.11")

snapshots = modal.Volume.from_name("nz-snapshots")
tokenizers = modal.Volume.from_name("nz-tokenizers")
checkpoints = modal.Volume.from_name("nz-checkpoints")
metrics = modal.Volume.from_name("nz-metrics")
VOLUMES = {
    "/vol/snapshots": snapshots,
    "/vol/tokenizers": tokenizers,
    "/vol/checkpoints": checkpoints,
    "/vol/metrics": metrics,
}

TRAIN_PLAN = JobPlan(
    name="f2-first-real-data-smoke",
    kind="gpu",
    gpu=GPU_ID_A100_80GB,
    gpu_count=1,
    cpu_cores=2.0,
    memory_gib=8.0,
    est_duration_s=1800,
    timeout_s=TIMEOUT_S,
    max_retries=0,
    est_extra_infra_usd=0.0,
    est_storage_gib=0.25,
    termination="engine stops by 1800 s / $1.423728 / smoke bounds; provider timeout 2100 s; one A100-80GB; no retries",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
def train_remote(snapshot_id: str, tokenizer_name: str, run_id: str, authorization: dict) -> dict:
    import torch

    from rina.training.engine import run

    cfg = Path("/repo") / CONFIG_REL
    snapshot = Path("/vol/snapshots") / snapshot_id
    tokenizer = Path("/vol/tokenizers") / tokenizer_name
    output = Path("/vol/checkpoints") / run_id
    auth_path = Path("/tmp/first-learning-authorization.json")
    auth_path.write_text(json.dumps(authorization, sort_keys=True) + "\n", encoding="utf-8")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing a CPU substitution")
    device = torch.cuda.get_device_properties(0)
    if "A100" not in device.name or device.total_memory < 75 * 2**30:
        raise RuntimeError(f"expected A100-80GB, got {device.name} with {device.total_memory} bytes")
    if not snapshot.is_dir() or not tokenizer.is_dir() or output.exists():
        raise FileNotFoundError("bound input missing or output run id already exists")

    manifest = snapshot / "manifest.json"
    tokenizer_manifest = tokenizer / "manifest.json"
    if _sha(cfg) != authorization["config_sha256"]:
        raise PermissionError("remote run config hash differs from the signed binding")
    if snapshot_id != authorization["snapshot"] or _sha(manifest) != authorization["snapshot_manifest_sha256"]:
        raise PermissionError("remote snapshot differs from the signed binding")
    if _sha(tokenizer_manifest) != authorization["tokenizer_manifest_sha256"]:
        raise PermissionError("remote tokenizer differs from the signed binding")

    run(cfg, snapshot, tokenizer, output, auth_path)
    checkpoint = output / "checkpoint.pt"
    best = output / "best-validation.pt"
    run_manifest = output / "manifest.json"
    curve = output / "metrics.jsonl"
    for artifact in (checkpoint, best, run_manifest, curve):
        if not artifact.is_file():
            raise RuntimeError(f"required training artifact missing: {artifact.name}")

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    best_state = torch.load(best, map_location="cpu", weights_only=False)
    manifest_data = json.loads(run_manifest.read_text(encoding="utf-8"))
    if state.get("run_id") != manifest_data.get("run_id") or best_state.get("run_id") != manifest_data.get("run_id"):
        raise RuntimeError("checkpoint run identity differs from the run manifest")
    model_tensors = state["training"]["model"]
    if not model_tensors or any(not torch.isfinite(t).all() for t in model_tensors.values()):
        raise RuntimeError("checkpoint model weights are missing or nonfinite")
    if manifest_data["parameters"] != 5_575_944:
        raise RuntimeError(f"unexpected parameter count: {manifest_data['parameters']}")

    integrity = {
        "checkpoint_sha256": _sha(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "best_validation_sha256": _sha(best),
        "best_validation_bytes": best.stat().st_size,
        "run_manifest_sha256": _sha(run_manifest),
        "metrics_sha256": _sha(curve),
        "checkpoint_loadable": True,
        "checkpoint_model_finite": True,
        "run_identity_matches": True,
        "parameters": manifest_data["parameters"],
        "last_step": state["training"]["step"],
        "gpu": device.name,
        "gpu_memory_bytes": device.total_memory,
    }
    (output / "integrity.json").write_text(json.dumps(integrity, indent=2, sort_keys=True) + "\n")
    metrics_out = Path("/vol/metrics") / run_id
    metrics_out.mkdir(parents=True, exist_ok=False)
    for name in ("manifest.json", "metrics.jsonl", "integrity.json"):
        shutil.copy2(output / name, metrics_out / name)
    checkpoints.commit()
    metrics.commit()
    return integrity | {"checkpoint_path": str(checkpoint), "metrics_path": str(metrics_out)}


@app.local_entrypoint()
def train(authorization: str) -> None:
    approval_path = Path(authorization)
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    require_authorization(TRAIN_PLAN, approval_path)
    cfg = _REPO / CONFIG_REL
    snapshot_manifest = _REPO / "data/snapshots" / SNAPSHOT_ID / "manifest.json"
    tokenizer_manifest = _REPO / "artifacts/first-learning-20261203" / TOKENIZER_NAME / "manifest.json"
    expected = {
        "owner": "Fernando Albornoz",
        "signed_on": "2026-12-03",
        "action": "f2-training",
        "run_id": RUN_ID,
        "config_sha256": _sha(cfg),
        "snapshot": SNAPSHOT_ID,
        "snapshot_manifest_sha256": _sha(snapshot_manifest),
        "tokenizer_manifest_sha256": _sha(tokenizer_manifest),
    }
    if any(approval.get(k) != v for k, v in expected.items()):
        raise PermissionError("authorization does not bind the exact owner, config, snapshot, tokenizer and run")
    if approval.get("tokenizer_name") != TOKENIZER_NAME:
        raise PermissionError("authorization does not bind the selected BPE tokenizer")
    result = train_remote.remote(SNAPSHOT_ID, TOKENIZER_NAME, RUN_ID, approval)
    print(json.dumps(result, indent=2, sort_keys=True))
