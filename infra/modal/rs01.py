"""F2-RS01 on Modal: router stability pairs (tier 1), corrected controls (tier 2), CPU n-gram baselines and a CPU
checkpoint-integrity pass. Invoke as a module, one entrypoint per call:

    modal run -m infra.modal.rs01::tier1 --authorization research/f2/rs01-20261203/authorization.json

Reliability rules (research/f2/rs01-20261203/protocol.md section 7):
* every remote function returns ONE JSON string built from JSON-native values (``serialize_result``: str subclasses
  such as ``TorchVersion`` are converted with ``str()`` explicitly); the evidence itself is written to the
  ``nz-checkpoints`` volume and committed after every arm, so a result-transfer failure never loses or repeats an arm;
* an arm directory is write-once; an arm whose ``status.json`` says ``completed`` is skipped on any re-launch, an
  incomplete one is renamed aside (never deleted, never overwritten);
* nothing outside ``rina-rs01-20261203/`` is ever opened for writing; every protected checkpoint is re-hashed before
  and after each GPU job;
* the launcher exits nonzero when a required arm is not ``completed``.
"""

from __future__ import annotations

import json
import math
import os
import py_compile
import time
import traceback
from pathlib import Path

import modal
from infra.modal.plan import GPU_ID_A100_80GB
from infra.modal.rs01_plan import (
    ALL_ARMS,
    APP_NAME,
    CONFIG_DIR,
    CONTROL_SEEDS,
    PLANS,
    TIER1_ARMS,
    TIER2_ARMS,
    config_digests,
    execution_sources,
    expected_total_usd,
    load_approval,
    plan_digests,
    require_plan_approval,
    worst_case_total_usd,
)
from infra.modal.rs01_plan import (
    sha256_file as _sha,
)

OUTPUT_ROOT = "rina-rs01-20261203"
RESULT_DIR = "research/f2/rs01-20261203/results"
SNAPSHOT_ID = "711252cc29045574b706f86d8a1df6052f6a1c4007901a328c82c3b3e947f1cf"
TOKENIZER_NAME = "tokenizer-bpe-final1"
HOURLY_RATE_USD = 2.847456
ARM_OVERHEAD_S = 40.0  # setup before and hashing after the in-loop guard of an arm
TIMEOUT_MARGIN_S = 40.0  # a new arm starts only if its worst case ends this long before the provider timeout

IMAGE_ENV = {
    "NZ_IMAGE_VERSION": "2026-12-03.rs01",
    "PYTHONHASHSEED": "0",
    "PYTHONPATH": "/repo/src:/repo",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}
DETERMINISTIC_CUBLAS = {":4096:8", ":16:8"}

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


# ---------------------------------------------------------------------------------------------------------------
# Pure helpers (no cloud, no torch): bindings, serialization, hashing
# ---------------------------------------------------------------------------------------------------------------
def jsonable(value, where="result"):
    """Strictly JSON-native copy. ``str`` subclasses (``torch.__version__`` is a ``TorchVersion``) are converted with
    ``str()`` explicitly; anything else that is not a plain JSON type raises (never pickled across the boundary)."""
    if value is None or type(value) in (bool, int):
        return value
    if isinstance(value, str):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"nonfinite float at {where}")
        return float(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v, f"{where}.{k}") for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v, f"{where}[{i}]") for i, v in enumerate(value)]
    raise TypeError(f"non-serializable {type(value).__name__} at {where}")


def serialize_result(result) -> str:
    text = json.dumps(jsonable(result), sort_keys=True, allow_nan=False)
    if json.loads(text) != jsonable(result):
        raise ValueError("result does not round-trip through JSON")
    return text


def check_bindings(approval: dict, root: Path) -> list[str]:
    """Pure checks (no cloud call): digests of arm configs, execution sources, protocol parameters of every arm."""
    problems = []
    if approval.get("configs") != config_digests(root):
        problems.append("config digests differ from the authorization")
    if approval.get("execution_sources") != execution_sources(root):
        problems.append("execution-source digests differ from the authorization")
    if approval.get("plans") != plan_digests():
        problems.append("plan digests differ from the authorization")
    if IMAGE_ENV.get("CUBLAS_WORKSPACE_CONFIG") not in DETERMINISTIC_CUBLAS:
        problems.append("image does not set a deterministic CUBLAS_WORKSPACE_CONFIG")
    base = None
    for name in ALL_ARMS:
        cfg = json.loads((root / CONFIG_DIR / f"{name}.json").read_text(encoding="utf-8"))
        if cfg["precision"] != "fp32" or cfg["tf32"] or cfg["accumulation"] != 1 or cfg["max_steps"] != 100:
            problems.append(f"config {name} violates the registered protocol")
        if cfg["name"] != name or cfg["init_seed"] != cfg["data_seed"] or cfg["device"] != "cuda":
            problems.append(f"config {name}: name/seed pairing/device invalid")
        if cfg["kind"] == "f1":
            expected_router = 0.0005 if name.startswith("f1rs01") else 0.001
            if cfg["lr"] != 0.001 or cfg["router_lr"] != expected_router:
                problems.append(f"config {name}: learning rates differ from the registered arms")
        shared = {k: v for k, v in cfg.items() if k in ("model", "betas", "weight_decay", "clip_norm", "balance_coef")}
        base = base or shared
        if shared != base:
            problems.append(f"config {name}: shared hyperparameters differ")
    return problems


def preflight(authorization: str = "research/f2/rs01-20261203/authorization.json") -> None:
    """CI preflight, no GPU, no Modal call: authorization/plan binding, digests, config validity, syntax,
    result serialization (including a ``str`` subclass standing in for TorchVersion). Raises on any problem."""
    approval = load_approval(authorization)
    for key in PLANS:
        require_plan_approval(key, approval)
    problems = check_bindings(approval, _REPO)
    for rel in execution_sources(_REPO):
        if rel.endswith(".py"):
            py_compile.compile(str(_REPO / rel), doraise=True, cfile=None)

    class _TorchVersionLike(str):  # same shape as torch.torch_version.TorchVersion
        pass

    payload = serialize_result({"torch": _TorchVersionLike("2.15.0+cu132"), "runs": {"a": {"x": 1.5, "y": None}}})
    if '"torch": "2.15.0+cu132"' not in payload:
        problems.append("result serialization did not convert the str subclass")
    if problems:
        raise SystemExit("PREFLIGHT FAILED: " + "; ".join(problems))
    print(
        "PREFLIGHT OK: plans",
        json.dumps(plan_digests(), sort_keys=True),
        "| worst-case USD",
        round(worst_case_total_usd(), 4),
        "| expected USD",
        round(expected_total_usd(), 4),
        "| limit",
        approval["spend_limit_usd"],
    )


def verify_protected(vol_root: Path, protected: dict) -> dict:
    """Re-hash every protected checkpoint (read-only). Returns {path: {expected, actual, ok}}."""
    items = {protected["first_checkpoint"]["path"]: protected["first_checkpoint"]["sha256"], **protected["dynamics"]}
    out = {}
    for rel, expected in sorted(items.items()):
        path = vol_root / rel
        actual = _sha(path) if path.is_file() else None
        out[rel] = {"expected": expected, "actual": actual, "ok": actual == expected}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Remote jobs
# ---------------------------------------------------------------------------------------------------------------
def _common_checks(approval: dict, key: str) -> None:
    require_plan_approval(key, approval)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in DETERMINISTIC_CUBLAS:
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG missing or not deterministic; refusing to run")
    if approval.get("execution_sources") != execution_sources(Path("/repo")):
        raise PermissionError("remote execution sources differ from the signed binding")
    if approval.get("configs") != config_digests(Path("/repo")):
        raise PermissionError("remote configs differ from the signed binding")
    snapshot, tokenizer = Path("/vol/snapshots") / SNAPSHOT_ID, Path("/vol/tokenizers") / TOKENIZER_NAME
    if approval["snapshot"] != SNAPSHOT_ID or _sha(snapshot / "manifest.json") != approval["snapshot_manifest_sha256"]:
        raise PermissionError("remote snapshot differs from the signed binding")
    if _sha(tokenizer / "manifest.json") != approval["tokenizer_manifest_sha256"]:
        raise PermissionError("remote tokenizer differs from the signed binding")


def _move_aside(path: Path) -> str:
    n = 1
    while (path.parent / f"{path.name}.incomplete-{n}").exists():
        n += 1
    target = path.parent / f"{path.name}.incomplete-{n}"
    path.rename(target)
    return target.name


def _gpu_job(tier: str, approval: dict, arm_names: tuple) -> str:
    job_start = time.monotonic()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing a CPU substitution")
    device = torch.cuda.get_device_properties(0)
    if "A100" not in device.name or device.total_memory < 75 * 2**30:
        raise RuntimeError(f"expected A100-80GB, got {device.name} with {device.total_memory} bytes")
    _common_checks(approval, tier)
    import importlib

    for module in ("rina.training.rs01", "rina.training.rs01_controls", "infra.modal.rs01_plan"):
        importlib.import_module(module)
    from rina.training.rs01 import InitGateFailed, run_arm

    vol = Path("/vol/checkpoints")
    protected = json.loads((Path("/repo") / CONFIG_DIR / "protected.json").read_text(encoding="utf-8"))
    before = verify_protected(vol, protected)
    if not all(v["ok"] for v in before.values()):
        raise RuntimeError(
            "protected checkpoint hash mismatch BEFORE the job; aborting before any arm: " + json.dumps(before)
        )
    out_root = vol / OUTPUT_ROOT
    out_root.mkdir(parents=True, exist_ok=True)
    snapshot, tokenizer = Path("/vol/snapshots") / SNAPSHOT_ID, Path("/vol/tokenizers") / TOKENIZER_NAME
    auth_path = Path("/tmp/rs01-authorization.json")  # noqa: S108
    auth_path.write_text(json.dumps(approval, sort_keys=True) + "\n", encoding="utf-8")

    result: dict = {
        "tier": tier,
        "gpu": device.name,
        "gpu_memory_bytes": device.total_memory,
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "protected_before": before,
        "arms": {},
    }
    comparators: dict = {}
    if tier == "tier2":  # same-seed Foundation initial statistics, computed in this container with the same code
        result["comparators"] = {}
        for seed in CONTROL_SEEDS:
            cname = f"f1ref-s{seed}"
            cdir = out_root / "comparators" / cname
            if cdir.exists():
                _move_aside(cdir)
            cmp_summary = run_arm(
                Path("/repo") / CONFIG_DIR / f"{cname}.json", snapshot, tokenizer, cdir, auth_path, init_only=True
            )
            comparators[seed] = cmp_summary["init_report"]
            tier1_file = out_root / cname / "init_report.json"
            result["comparators"][cname] = {
                "init_report": comparators[seed],
                "equals_tier1_init_report": (
                    json.loads(tier1_file.read_text(encoding="utf-8")) == comparators[seed]
                    if tier1_file.is_file()
                    else None
                ),
            }
        checkpoints.commit()

    for name in arm_names:
        elapsed = time.monotonic() - job_start
        cfg_path = Path("/repo") / CONFIG_DIR / f"{name}.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        arm_dir = out_root / name
        status_file = arm_dir / "status.json"
        if status_file.is_file() and json.loads(status_file.read_text(encoding="utf-8")).get("status") == "completed":
            result["arms"][name] = {"status": "completed", "note": "already completed earlier; not rerun"}
            continue
        if elapsed + cfg["max_seconds"] + ARM_OVERHEAD_S > PLANS[tier].timeout_s - TIMEOUT_MARGIN_S:
            result["arms"][name] = {"status": "not_started", "reason": f"job elapsed {elapsed:.0f} s; timeout margin"}
            continue
        entry: dict = {}
        if arm_dir.exists():
            entry["moved_aside"] = _move_aside(arm_dir)
        started = time.monotonic()
        try:
            summary = run_arm(
                cfg_path, snapshot, tokenizer, arm_dir, auth_path, comparator=comparators.get(cfg["init_seed"])
            )
            integrity = summary["integrity"]
            entry["status"] = (
                "completed"
                if integrity["all_loadable_finite"] and integrity["final_model_matches_live_state"]
                else "integrity_violation"
            )
            entry["parameters"] = summary["parameters"]
            entry["validation_ce_by_step"] = {s: v["validation"]["ce"] for s, v in summary["original_schedule"].items()}
            entry["checkpoint_sha256"] = integrity["files"]["checkpoint.pt"]["sha256"]
        except InitGateFailed as exc:
            entry["status"] = "init_gate_failed"
            entry["error"] = str(exc)
        except BaseException as exc:  # record and continue; never mask
            entry["status"] = "failed"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["traceback"] = traceback.format_exc()
        entry["wall_seconds"] = time.monotonic() - started
        arm_dir.mkdir(parents=True, exist_ok=True)
        (arm_dir / "status.json").write_text(
            json.dumps(jsonable(entry), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        result["arms"][name] = entry
        checkpoints.commit()  # partial results are persisted after EVERY arm
        torch.cuda.empty_cache()

    after = verify_protected(vol, protected)
    result["protected_after"] = after
    result["protected_all_ok"] = all(v["ok"] for v in after.values())
    result["job_wall_seconds"] = time.monotonic() - job_start
    result["job_estimated_compute_usd_at_config_rate"] = result["job_wall_seconds"] * HOURLY_RATE_USD / 3600
    text = serialize_result(result)
    (out_root / f"job-{tier}.json").write_text(text + "\n", encoding="utf-8")
    checkpoints.commit()
    return text


def _gpu_kwargs(timeout: int) -> dict:
    return {
        "image": image,
        "gpu": GPU_ID_A100_80GB,
        "cpu": (2.0, 2.0),
        "memory": (8192, 8192),
        "timeout": timeout,
        "startup_timeout": 180,
        "scaledown_window": 2,
        "retries": 0,
        "max_containers": 1,
        "volumes": VOLUMES,
        "block_network": True,
    }


@app.function(**_gpu_kwargs(PLANS["tier1"].timeout_s))
def tier1_remote(authorization_json: str) -> str:
    return _gpu_job("tier1", json.loads(authorization_json), TIER1_ARMS)


@app.function(**_gpu_kwargs(PLANS["tier2"].timeout_s))
def tier2_remote(authorization_json: str) -> str:
    return _gpu_job("tier2", json.loads(authorization_json), TIER2_ARMS)


@app.function(  # CPU only: never a GPU
    image=image,
    cpu=(2.0, 2.0),
    memory=(8192, 8192),
    timeout=PLANS["baselines"].timeout_s,
    startup_timeout=180,
    scaledown_window=2,
    retries=0,
    max_containers=1,
    volumes=VOLUMES,
    block_network=True,
)
def baselines_remote(authorization_json: str) -> str:
    approval = json.loads(authorization_json)
    _common_checks(approval, "baselines")
    from rina.training.rs01_ngram import run_baselines

    out_root = Path("/vol/checkpoints") / OUTPUT_ROOT
    out_root.mkdir(parents=True, exist_ok=True)
    target = out_root / "baselines.json"
    if not target.is_file():
        run_baselines(Path("/vol/snapshots") / SNAPSHOT_ID, Path("/vol/tokenizers") / TOKENIZER_NAME, target)
        checkpoints.commit()
    return serialize_result({"baselines": json.loads(target.read_text(encoding="utf-8"))})


@app.function(  # CPU only: read-only hashing of every checkpoint
    image=image,
    cpu=(2.0, 2.0),
    memory=(8192, 8192),
    timeout=PLANS["integrity"].timeout_s,
    startup_timeout=180,
    scaledown_window=2,
    retries=0,
    max_containers=1,
    volumes=VOLUMES,
    block_network=True,
)
def integrity_remote(authorization_json: str) -> str:
    approval = json.loads(authorization_json)
    require_plan_approval("integrity", approval)
    vol = Path("/vol/checkpoints")
    protected = json.loads((Path("/repo") / CONFIG_DIR / "protected.json").read_text(encoding="utf-8"))
    result = {"protected": verify_protected(vol, protected), "new_checkpoints": {}}
    for name in ALL_ARMS:
        path = vol / OUTPUT_ROOT / name / "integrity.json"
        if not path.is_file():
            result["new_checkpoints"][name] = {"present": False}
            continue
        recorded = json.loads(path.read_text(encoding="utf-8"))["files"]
        result["new_checkpoints"][name] = {
            "present": True,
            "files": {
                f: {"recorded": v["sha256"], "actual": _sha(vol / OUTPUT_ROOT / name / f)} for f, v in recorded.items()
            },
        }
    result["all_ok"] = all(v["ok"] for v in result["protected"].values()) and all(
        v["recorded"] == v["actual"] for e in result["new_checkpoints"].values() for v in e.get("files", {}).values()
    )
    return serialize_result(result)


# ---------------------------------------------------------------------------------------------------------------
# Local entrypoints (run on the CI runner; Modal client only, no torch)
# ---------------------------------------------------------------------------------------------------------------
def _launch(key: str, remote_fn, authorization: str, required: tuple = ()) -> None:
    approval_path = Path(authorization)
    approval = load_approval(approval_path)
    require_plan_approval(key, approval)
    problems = check_bindings(approval, _REPO)
    if problems:
        raise PermissionError("; ".join(problems))
    out_dir = _REPO / RESULT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        text = remote_fn.remote(json.dumps(approval, sort_keys=True))
        result = json.loads(text)
    except BaseException as exc:  # the volume holds whatever finished; do NOT rerun completed arms
        note = {
            "key": key,
            "error": f"{type(exc).__name__}: {exc}",
            "instruction": "fetch from the volume; never rerun",
        }
        (out_dir / f"{key}-transfer-failure.json").write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
        print("RESULT TRANSFER OR REMOTE FAILURE (arms already finished are on the volume):", json.dumps(note))
        raise SystemExit(3) from exc
    (out_dir / f"{key}-job.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("arms", "protected_before", "protected_after")}, indent=2
        )
    )
    statuses = {n: e.get("status") for n, e in result.get("arms", {}).items()}
    print(json.dumps(statuses, indent=2))
    bad = [n for n in required if statuses.get(n) != "completed"]
    if bad or result.get("protected_all_ok") is False or result.get("all_ok") is False:
        raise SystemExit(
            f"NOT CLEAN: required arms not completed: {bad}; protected ok: {result.get('protected_all_ok')}"
        )


@app.local_entrypoint()
def tier1(authorization: str) -> None:
    _launch("tier1", tier1_remote, authorization, TIER1_ARMS)


@app.local_entrypoint()
def tier2(authorization: str) -> None:
    _launch("tier2", tier2_remote, authorization, TIER2_ARMS)


@app.local_entrypoint()
def baselines(authorization: str) -> None:
    _launch("baselines", baselines_remote, authorization)


@app.local_entrypoint()
def integrity(authorization: str) -> None:
    _launch("integrity", integrity_remote, authorization)
