# ruff: noqa: E501
"""F3-A on Modal: three Foundation F1 arms (one A100-80GB job, region ``us``) and two CPU checks. Invoke as a module:

    modal run -m infra.modal.f3a::stage  --authorization research/f3a/authorization.json
    modal run -m infra.modal.f3a::before --authorization research/f3a/authorization.json
    modal run -m infra.modal.f3a::train  --authorization research/f3a/authorization.json
    modal run -m infra.modal.f3a::after  --authorization research/f3a/authorization.json

Reliability rules (the RS01 rules, unchanged): every remote function returns ONE JSON string built from JSON-native values
(``str()`` is applied explicitly to ``TorchVersion``); evidence is written to the ``nz-checkpoints`` volume after every arm;
an arm directory is write-once, an arm whose ``status.json`` says ``completed`` is skipped on any re-launch and an
incomplete one is renamed aside (never deleted); nothing outside ``rina-f3a-20261210/`` is opened for writing; the launcher
exits nonzero when a required arm is not ``completed``. The GPU job refuses to start outside a United States region.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import py_compile
import time
import traceback
from pathlib import Path

import modal
from infra.modal.f3a_plan import (
    APP_NAME,
    ARMS,
    CONFIG_DIR,
    GATES_DIR,
    OUTPUT_ROOT,
    PLANS,
    REGION,
    config_digests,
    execution_sources,
    expected_total_usd,
    load_approval,
    plan_digests,
    require_plan_approval,
    worst_case_total_usd,
)
from infra.modal.f3a_plan import sha256_file as _sha
from infra.modal.plan import GPU_ID_A100_80GB

SNAPSHOT_ID = "1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb"
TOKENIZER_NAME = "tokenizer-bpe8192-f3"
RESULT_DIR = "research/f3a/results"
HOURLY_RATE_USD = 2.847456 * 1.15
ARM_OVERHEAD_S = 40.0  # arm setup before and hashing after the in-loop guard
TIMEOUT_MARGIN_S = 40.0  # a new arm starts only if its worst case ends this long before the provider timeout

IMAGE_ENV = {
    "NZ_IMAGE_VERSION": "2026-12-03.f3a",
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

HF_DATASET = "ferxalb/nightfall-zero-corpus"
HF_DATASET_REVISION = "7422bfa80e31010daca29c901007f47abcf8232d"
HF_SECRET = "huggingface-secret"  # noqa: S105 - the NAME of a Modal secret already held by the owner; no value is read or printed
STAGE_PARTS = 6
ARCHIVE_B64_SHA256 = "f4034e085cbacbf42db857bb17d3c73c32d7a5a68a5d651a6fd27a11bf2b585a"
ARCHIVE_TAR_SHA256 = "d6d8e4e1b516f96b7c35f39640ff4bc8a217a8d55698474bc88bdcb818e6c029"


def _mount(img):
    for directory in ("src", "infra"):
        img = img.add_local_dir(_REPO / directory, f"/repo/{directory}")
    img = img.add_local_dir(_REPO / CONFIG_DIR, f"/repo/{CONFIG_DIR}")
    return img.add_local_file(_REPO / GATES_DIR / "accounting.json", f"/repo/{GATES_DIR}/accounting.json")


if modal.is_local():
    # GPU image: the environment pinned by uv.lock (torch, sentencepiece). CPU checks use a slim image (stdlib only).
    image = _mount(
        modal.Image.debian_slim(python_version="3.11")
        .uv_sync(str(_REPO), extras=["neural", "tokenizer"], frozen=True, extra_options="--no-install-project")
        .run_commands("rm -f /.uv/pyproject.toml /.uv/uv.lock")
        .env(IMAGE_ENV)
        .workdir("/repo")
    )
    slim_image = _mount(modal.Image.debian_slim(python_version="3.11").env(IMAGE_ENV).workdir("/repo"))
else:
    image = slim_image = modal.Image.debian_slim(python_version="3.11")

snapshots = modal.Volume.from_name("nz-snapshots")
tokenizers = modal.Volume.from_name("nz-tokenizers")
checkpoints = modal.Volume.from_name("nz-checkpoints")
VOLUMES = {"/vol/snapshots": snapshots, "/vol/tokenizers": tokenizers, "/vol/checkpoints": checkpoints}


# ---------------------------------------------------------------------------------------------------------------
# Pure helpers (no cloud, no torch)
# ---------------------------------------------------------------------------------------------------------------
def jsonable(value, where="result"):
    """Strictly JSON-native copy; ``str`` subclasses (``torch.__version__``) are converted with ``str()`` explicitly."""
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
    """Pure checks (no cloud call): digests of arm configs, execution sources, plans and protocol parameters."""
    problems = []
    if approval.get("configs") != config_digests(root):
        problems.append("config digests differ from the authorization")
    if approval.get("execution_sources") != execution_sources(root):
        problems.append("execution-source digests differ from the authorization")
    if approval.get("plans") != plan_digests():
        problems.append("plan digests differ from the authorization")
    if IMAGE_ENV.get("CUBLAS_WORKSPACE_CONFIG") not in DETERMINISTIC_CUBLAS:
        problems.append("image does not set a deterministic CUBLAS_WORKSPACE_CONFIG")
    if REGION != ["us"]:
        problems.append("execution region is not the broad United States region")
    base = None
    for name in ARMS:
        cfg = json.loads((root / CONFIG_DIR / f"{name}.json").read_text(encoding="utf-8"))
        if cfg["precision"] != "fp32" or cfg["tf32"] or cfg["accumulation"] != 1 or cfg["max_steps"] != 1000:
            problems.append(f"config {name} violates the registered protocol")
        if cfg["name"] != name or cfg["init_seed"] != cfg["data_seed"] or cfg["device"] != "cuda":
            problems.append(f"config {name}: name/seed pairing/device invalid")
        if cfg["lr"] != 0.001 or cfg["router_lr"] != 0.001 or cfg["warmup_steps"] != 50 or cfg["batch_size"] != 64:
            problems.append(f"config {name}: optimisation settings differ from the registered ones")
        shared = {k: v for k, v in cfg.items() if k not in ("name", "init_seed", "data_seed")}
        base = base or shared
        if shared != base:
            problems.append(f"config {name}: shared hyperparameters differ")
    return problems


def preflight(authorization: str = "research/f3a/authorization.json") -> None:
    """CI preflight, no GPU, no Modal call: authorization/plan binding, digests, config validity, syntax, serialization."""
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


def protected_map(root: Path) -> dict:
    protected = json.loads((root / CONFIG_DIR / "protected.json").read_text(encoding="utf-8"))
    items = {protected["first_checkpoint"]["path"]: protected["first_checkpoint"]["sha256"]}
    items.update(protected["dynamics"])
    items.update(protected["rs01"])
    return items


def verify_protected(vol_root: Path, items: dict) -> dict:
    """Re-hash every protected checkpoint (read-only). Returns {path: {expected, actual, ok}}."""
    out = {}
    for rel, expected in sorted(items.items()):
        path = vol_root / rel
        actual = _sha(path) if path.is_file() else None
        out[rel] = {"expected": expected, "actual": actual, "ok": actual == expected}
    return out


def verify_inputs(approval: dict) -> dict:
    """Hashes of the staged snapshot and tokenizer against the authorization (read-only)."""
    snapshot, tokenizer = Path("/vol/snapshots") / SNAPSHOT_ID, Path("/vol/tokenizers") / TOKENIZER_NAME
    actual = {
        "snapshot_manifest_sha256": _sha(snapshot / "manifest.json"),
        "snapshot_parquet_sha256": _sha(snapshot / "corpus.parquet"),
        "tokenizer_manifest_sha256": _sha(tokenizer / "manifest.json"),
        "tokenizer_model_sha256": _sha(tokenizer / "tokenizer.model"),
    }
    expected = {k: approval.get(k) for k in actual}
    return {
        "expected": expected,
        "actual": actual,
        "ok": expected == actual and approval.get("snapshot") == SNAPSHOT_ID,
    }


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
    inputs = verify_inputs(approval)
    if not inputs["ok"]:
        raise PermissionError("remote snapshot/tokenizer differ from the signed binding: " + json.dumps(inputs))


def _move_aside(path: Path) -> str:
    n = 1
    while (path.parent / f"{path.name}.incomplete-{n}").exists():
        n += 1
    target = path.parent / f"{path.name}.incomplete-{n}"
    path.rename(target)
    return target.name


def _train_job(approval: dict) -> str:
    job_start = time.monotonic()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing a CPU substitution")
    device = torch.cuda.get_device_properties(0)
    if "A100" not in device.name or device.total_memory < 75 * 2**30:
        raise RuntimeError(f"expected A100-80GB, got {device.name} with {device.total_memory} bytes")
    region = os.environ.get("MODAL_REGION", "")
    if not region.lower().startswith("us"):
        raise RuntimeError(f"execution location {region!r} is not a United States region; refusing to run")
    _common_checks(approval, "train")
    from rina.training.f3a import run_f3a_arm

    accounting = json.loads((Path("/repo") / GATES_DIR / "accounting.json").read_text(encoding="utf-8"))["by_seed"]
    vol = Path("/vol/checkpoints")
    out_root = vol / OUTPUT_ROOT
    out_root.mkdir(parents=True, exist_ok=True)
    snapshot, tokenizer = Path("/vol/snapshots") / SNAPSHOT_ID, Path("/vol/tokenizers") / TOKENIZER_NAME
    auth_path = Path("/tmp/f3a-authorization.json")  # noqa: S108
    auth_path.write_text(json.dumps(approval, sort_keys=True) + "\n", encoding="utf-8")

    result: dict = {
        "gpu": device.name,
        "gpu_memory_bytes": device.total_memory,
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "modal_region": region,
        "modal_cloud_provider": os.environ.get("MODAL_CLOUD_PROVIDER"),
        "arms": {},
    }
    for name in ARMS:
        elapsed = time.monotonic() - job_start
        cfg_path = Path("/repo") / CONFIG_DIR / f"{name}.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        arm_dir = out_root / name
        status_file = arm_dir / "status.json"
        if status_file.is_file() and json.loads(status_file.read_text(encoding="utf-8")).get("status") == "completed":
            result["arms"][name] = {"status": "completed", "note": "already completed earlier; not rerun"}
            continue
        if elapsed + cfg["max_seconds"] + ARM_OVERHEAD_S > PLANS["train"].timeout_s - TIMEOUT_MARGIN_S:
            result["arms"][name] = {"status": "not_started", "reason": f"job elapsed {elapsed:.0f} s; timeout margin"}
            continue
        entry: dict = {}
        if arm_dir.exists():
            entry["moved_aside"] = _move_aside(arm_dir)
        started = time.monotonic()
        try:
            summary = run_f3a_arm(
                cfg_path, snapshot, tokenizer, arm_dir, auth_path, expected_accounting=accounting[str(cfg["init_seed"])]
            )
            integrity = summary["integrity"]
            clean = (
                integrity["all_loadable_finite"]
                and integrity["final_model_matches_live_state"]
                and summary["exposure"]["matches_preflight_accounting"]
            )
            entry["status"] = "completed" if clean else "integrity_violation"
            entry["parameters"] = summary["parameters"]
            entry["validation_ce_by_step"] = {s: v["validation"]["ce"] for s, v in summary["evaluation_points"].items()}
            entry["checkpoint_sha256"] = integrity["files"]["checkpoint.pt"]["sha256"]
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

    result["job_wall_seconds"] = time.monotonic() - job_start
    result["job_estimated_compute_usd_at_config_rate"] = result["job_wall_seconds"] * HOURLY_RATE_USD / 3600
    text = serialize_result(result)
    (out_root / "job-train.json").write_text(text + "\n", encoding="utf-8")
    checkpoints.commit()
    return text


def _gpu_kwargs(timeout: int) -> dict:
    return {
        "image": image,
        "gpu": GPU_ID_A100_80GB,
        "region": REGION,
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


@app.function(**_gpu_kwargs(PLANS["train"].timeout_s))
def train_remote(authorization_json: str) -> str:
    return _train_job(json.loads(authorization_json))


def _cpu_kwargs(key: str) -> dict:
    return {
        "image": slim_image,
        "cpu": (2.0, 2.0),
        "memory": (8192, 8192),
        "timeout": PLANS[key].timeout_s,
        "startup_timeout": 180,
        "scaledown_window": 2,
        "retries": 0,
        "max_containers": 1,
        "volumes": VOLUMES,
        "block_network": True,
    }


def _stage_job(approval: dict) -> str:
    """Copy the frozen snapshot and tokenizer from the PRIVATE HF dataset to the volumes (new paths only, hashes verified)."""
    import base64
    import shutil
    import tarfile
    import tempfile
    import urllib.request

    require_plan_approval("stage", approval)
    names = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_API_TOKEN")
    token = next((os.environ[n] for n in names if os.environ.get(n)), "")
    if not token:
        present = sorted(k for k in os.environ if "HF" in k.upper() or "HUGGING" in k.upper())
        raise RuntimeError(f"secret {HF_SECRET} has none of the variables {names}; variable NAMES present: {present}")
    snapshot_dest, tokenizer_dest = Path("/vol/snapshots") / SNAPSHOT_ID, Path("/vol/tokenizers") / TOKENIZER_NAME
    work = Path(tempfile.mkdtemp())
    text = b""
    for i in range(STAGE_PARTS):
        url = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/{HF_DATASET_REVISION}/frozen/f3-frozen-b64.part{i:02d}.txt"
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})  # noqa: S310 - fixed https host
        with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
            text += response.read()
    if hashlib.sha256(text).hexdigest() != ARCHIVE_B64_SHA256:
        raise PermissionError("archive text hash differs from the registered one")
    archive = base64.b64decode(text)
    if hashlib.sha256(archive).hexdigest() != ARCHIVE_TAR_SHA256:
        raise PermissionError("archive hash differs from the registered one")
    (work / "f3.tar.xz").write_bytes(archive)
    with tarfile.open(work / "f3.tar.xz") as tar:
        tar.extractall(work / "data", filter="data")  # noqa: S202 - archive hash verified above
    src_snapshot, src_tokenizer = work / "data/snapshots" / SNAPSHOT_ID, work / "data/tokenizer-bpe8192"
    actual = {
        "snapshot_manifest_sha256": _sha(src_snapshot / "manifest.json"),
        "snapshot_parquet_sha256": _sha(src_snapshot / "corpus.parquet"),
        "tokenizer_manifest_sha256": _sha(src_tokenizer / "manifest.json"),
        "tokenizer_model_sha256": _sha(src_tokenizer / "tokenizer.model"),
    }
    expected = {k: approval.get(k) for k in actual}
    if actual != expected:
        raise PermissionError(
            "staged archive differs from the signed binding: " + json.dumps({"actual": actual, "expected": expected})
        )
    placed = {}
    for src, dest in ((src_snapshot, snapshot_dest), (src_tokenizer, tokenizer_dest)):
        if dest.exists():  # never overwrite: identical content is accepted, anything else is an error
            same = all(
                _sha(dest / f.name) == _sha(f) for f in src.iterdir() if f.is_file() and f.name != "tokenizer.vocab"
            )
            if not same:
                raise PermissionError(f"{dest} exists with different content; refusing to overwrite")
            placed[dest.name] = "already present, identical"
        else:
            shutil.copytree(src, dest)
            placed[dest.name] = "written"
    snapshots.commit()
    tokenizers.commit()
    return serialize_result(
        {
            "placed": placed,
            "hashes": actual,
            "all_ok": True,
            "variable_used": next(n for n in names if os.environ.get(n)),
        }
    )


@app.function(  # CPU only; network allowed ONLY for this job (the GPU job and the other CPU jobs block it)
    image=slim_image,
    cpu=(1.0, 1.0),
    memory=(2048, 2048),
    timeout=PLANS["stage"].timeout_s,
    startup_timeout=180,
    scaledown_window=2,
    retries=0,
    max_containers=1,
    volumes=VOLUMES,
    secrets=[modal.Secret.from_name(HF_SECRET)],
)
def stage_remote(authorization_json: str) -> str:
    return _stage_job(json.loads(authorization_json))


@app.function(**_cpu_kwargs("before"))  # CPU only: never a GPU
def before_remote(authorization_json: str) -> str:
    approval = json.loads(authorization_json)
    require_plan_approval("before", approval)
    if approval.get("execution_sources") != execution_sources(Path("/repo")):
        raise PermissionError("remote execution sources differ from the signed binding")
    result = {
        "inputs": verify_inputs(approval),
        "protected": verify_protected(Path("/vol/checkpoints"), protected_map(Path("/repo"))),
        "output_root_exists": (Path("/vol/checkpoints") / OUTPUT_ROOT).exists(),
    }
    result["all_ok"] = result["inputs"]["ok"] and all(v["ok"] for v in result["protected"].values())
    return serialize_result(result)


@app.function(**_cpu_kwargs("after"))  # CPU only: read-only hashing of every checkpoint
def after_remote(authorization_json: str) -> str:
    approval = json.loads(authorization_json)
    require_plan_approval("after", approval)
    vol = Path("/vol/checkpoints")
    result = {"protected": verify_protected(vol, protected_map(Path("/repo"))), "new_checkpoints": {}}
    for name in ARMS:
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
    approval = load_approval(Path(authorization))
    require_plan_approval(key, approval)
    problems = check_bindings(approval, _REPO)
    if problems:
        raise PermissionError("; ".join(problems))
    out_dir = _REPO / RESULT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = json.loads(remote_fn.remote(json.dumps(approval, sort_keys=True)))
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
    print(json.dumps({k: v for k, v in result.items() if k not in ("arms", "protected", "inputs")}, indent=2))
    statuses = {n: e.get("status") for n, e in result.get("arms", {}).items()}
    print(json.dumps(statuses, indent=2))
    bad = [n for n in required if statuses.get(n) != "completed"]
    if bad or result.get("all_ok") is False:
        raise SystemExit(f"NOT CLEAN: required arms not completed: {bad}; all_ok: {result.get('all_ok')}")


@app.local_entrypoint()
def stage(authorization: str) -> None:
    _launch("stage", stage_remote, authorization)


@app.local_entrypoint()
def before(authorization: str) -> None:
    _launch("before", before_remote, authorization)


@app.local_entrypoint()
def train(authorization: str) -> None:
    _launch("train", train_remote, authorization, ARMS)


@app.local_entrypoint()
def after(authorization: str) -> None:
    _launch("after", after_remote, authorization)
