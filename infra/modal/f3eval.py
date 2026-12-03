# ruff: noqa: E501
"""F3 Genesis capability evaluation on Modal (NOT LAUNCHED; requires research/f3b/eval-authorization.json signed by the owner).

    modal run -m infra.modal.f3eval::save_hf  --authorization research/f3b/eval-authorization.json   # CPU, ~USD 0.01
    modal run -m infra.modal.f3eval::evaluate --authorization research/f3b/eval-authorization.json   # one A100-80GB, <= USD 0.82 worst case

Guarantees (each is checkable in this file): the F3-A checkpoints are mounted READ-ONLY in both jobs; the GPU job has no network and writes only to
the NEW volume ``nz-eval``; the weights are hashed before and after every checkpoint; the test split is never loaded; remote functions return ONE
JSON string; a checkpoint that fails is recorded and the next one still runs; no checkpoint starts without enough time left before the deadline.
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
from infra.modal.f3a_plan import ARMS, CONFIG_DIR, REGION
from infra.modal.f3eval_plan import (
    APP_NAME,
    EVAL_ROOT,
    EVAL_VOLUME,
    HF_CHECKPOINT_REPO,
    PLANS,
    PROTOCOL,
    config_digests,
    execution_sources,
    load_approval,
    plan_digests,
    recorded_checkpoints,
    require_plan_approval,
    worst_case_total_usd,
)
from infra.modal.plan import GPU_ID_A100_80GB

SNAPSHOT_ID = "1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb"
TOKENIZER_NAME = "tokenizer-bpe8192-f3"
RESULT_DIR = "research/f3b/eval-results"
HF_SECRET = "huggingface-secret"  # noqa: S105 - NAME of an existing Modal secret; no value is read or printed
JOB_DEADLINE_S = 780.0  # internal; the provider timeout is 900 s
CHECKPOINT_BUDGET_S = 250.0
STARTUP_RESERVE_S = 60.0

IMAGE_ENV = {
    "NZ_IMAGE_VERSION": "2026-12-04.f3eval",
    "PYTHONHASHSEED": "0",
    "PYTHONPATH": "/repo/src:/repo",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}

app = modal.App(APP_NAME, include_source=False)
_REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")


def _mount(img):
    for directory in ("src", "infra"):
        img = img.add_local_dir(_REPO / directory, f"/repo/{directory}")
    img = img.add_local_dir(_REPO / CONFIG_DIR, f"/repo/{CONFIG_DIR}")
    return img.add_local_file(
        _REPO / PROTOCOL, f"/repo/{PROTOCOL}"
    )  # hashed by execution_sources(), must exist remotely


if modal.is_local():
    gpu_image = _mount(
        modal.Image.debian_slim(python_version="3.11")
        .uv_sync(str(_REPO), extras=["neural", "tokenizer"], frozen=True, extra_options="--no-install-project")
        .run_commands("rm -f /.uv/pyproject.toml /.uv/uv.lock")
        .env(IMAGE_ENV)
        .workdir("/repo")
    )
    hf_image = _mount(
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("huggingface_hub[hf_xet]==0.34.4")
        .env(IMAGE_ENV)
        .workdir("/repo")
    )
else:
    gpu_image = hf_image = modal.Image.debian_slim(python_version="3.11")

# Historical data is mounted READ-ONLY: a write to it raises, whatever the code does.
checkpoints_ro = modal.Volume.from_name("nz-checkpoints").read_only()
snapshots_ro = modal.Volume.from_name("nz-snapshots").read_only()
tokenizers_ro = modal.Volume.from_name("nz-tokenizers").read_only()
eval_volume = modal.Volume.from_name(
    EVAL_VOLUME, create_if_missing=True
)  # the only writable volume (new, results only)


def jsonable(value, where="result"):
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
    return json.dumps(jsonable(result), sort_keys=True, allow_nan=False)


def _sha(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


TEXT_KEYS = ("prompt_text", "generated_text", "prompt_ids", "generated_ids")


def git_safe(result: dict) -> dict:
    """Copy of a job result without any prompt/generated text or token ids (corpus-derived text never goes to Git).

    The full items stay on the private ``nz-eval`` volume; Git gets hashes and metrics only."""
    out = json.loads(json.dumps(result))
    for entry in out.get("arms", {}).values():
        for item in (entry.get("generation") or {}).get("items", []):
            item["prompt_sha256"] = hashlib.sha256(json.dumps(item.get("prompt_ids")).encode()).hexdigest()
            item["generated_text_sha256"] = hashlib.sha256(str(item.get("generated_text")).encode()).hexdigest()
            for key in TEXT_KEYS:
                item.pop(key, None)
    return out


def check_bindings(approval: dict, root: Path) -> list[str]:
    problems = []
    if approval.get("plans") != plan_digests():
        problems.append("plan digests differ from the authorization")
    if approval.get("execution_sources") != execution_sources(root):
        problems.append("execution-source digests differ from the authorization")
    if approval.get("configs") != config_digests(root):
        problems.append("config digests differ from the authorization")
    if approval.get("checkpoints") != recorded_checkpoints(root):
        problems.append("checkpoint hashes differ from the committed F3-A evidence")
    if REGION != ["us"]:
        problems.append("execution region is not the broad United States region")
    if approval.get("snapshot") != SNAPSHOT_ID:
        problems.append("authorization does not bind the F3-A snapshot")
    return problems


def preflight(authorization: str = "research/f3b/eval-authorization.json") -> None:
    """CI/launch preflight: no GPU, no Modal call."""
    approval = load_approval(authorization)
    for key in PLANS:
        require_plan_approval(key, approval)
    problems = check_bindings(approval, _REPO)
    for rel in execution_sources(_REPO):
        if rel.endswith(".py"):
            py_compile.compile(str(_REPO / rel), doraise=True, cfile=None)
    if problems:
        raise SystemExit("PREFLIGHT FAILED: " + "; ".join(problems))
    print("PREFLIGHT OK: worst-case USD", round(worst_case_total_usd(), 4), "limit", approval["spend_limit_usd"])


def _find_token() -> str:
    names = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_API_TOKEN")
    token = next((os.environ[n] for n in names if os.environ.get(n)), "")
    if not token:
        raise RuntimeError(f"secret {HF_SECRET} has none of the variables {names}")
    return token


# ---------------------------------------------------------------------------------------------------------------
# Job 1 (CPU): copy the three F3-A checkpoints to the private Hugging Face model repository
# ---------------------------------------------------------------------------------------------------------------
def _hf_save_job(approval: dict) -> str:
    from huggingface_hub import HfApi

    require_plan_approval("hf_save", approval)
    if approval.get("execution_sources") != execution_sources(Path("/repo")):
        raise PermissionError("remote execution sources differ from the signed binding")
    vol = Path("/vol/checkpoints")
    api = HfApi(token=_find_token())
    api.create_repo(HF_CHECKPOINT_REPO, repo_type="model", private=True, exist_ok=True)
    expected = approval["checkpoints"]
    result: dict = {"repo": HF_CHECKPOINT_REPO, "arms": {}}
    sources = {}
    for arm in ARMS:  # verify ALL hashes before uploading anything
        path = vol / "rina-f3a-20261210" / arm / "checkpoint.pt"
        actual = _sha(path) if path.is_file() else None
        result["arms"][arm] = {
            "expected": expected[arm]["checkpoint_sha256"],
            "actual": actual,
            "ok": actual == expected[arm]["checkpoint_sha256"],
        }
        sources[arm] = path
    if not all(v["ok"] for v in result["arms"].values()):
        result["all_ok"] = False
        return serialize_result(result)
    for arm in ARMS:
        entry = result["arms"][arm]
        api.upload_file(path_or_fileobj=str(sources[arm]), path_in_repo=f"{arm}/checkpoint.pt", repo_id=HF_CHECKPOINT_REPO, repo_type="model", commit_message=f"F3-A {arm} final checkpoint (sha256 {entry['actual'][:16]}…)")  # fmt: skip
        status = sources[arm].parent / "status.json"
        if status.is_file():
            api.upload_file(path_or_fileobj=str(status), path_in_repo=f"{arm}/status.json", repo_id=HF_CHECKPOINT_REPO, repo_type="model", commit_message=f"F3-A {arm} status")  # fmt: skip
    info = api.model_info(HF_CHECKPOINT_REPO, files_metadata=True)
    stored = {s.rfilename: (s.lfs.sha256 if s.lfs else None) for s in info.siblings}
    for arm in ARMS:
        result["arms"][arm]["stored_sha256"] = stored.get(f"{arm}/checkpoint.pt")
        result["arms"][arm]["stored_ok"] = stored.get(f"{arm}/checkpoint.pt") == expected[arm]["checkpoint_sha256"]
    result["all_ok"] = all(v["stored_ok"] for v in result["arms"].values())
    return serialize_result(result)


@app.function(  # CPU only; network allowed ONLY for this job
    image=hf_image,
    cpu=(2.0, 2.0),
    memory=(4096, 4096),
    timeout=PLANS["hf_save"].timeout_s,
    startup_timeout=180,
    scaledown_window=2,
    retries=0,
    max_containers=1,
    volumes={"/vol/checkpoints": checkpoints_ro},
    secrets=[modal.Secret.from_name(HF_SECRET)],
)
def hf_save_remote(authorization_json: str) -> str:
    return _hf_save_job(json.loads(authorization_json))


# ---------------------------------------------------------------------------------------------------------------
# Job 2 (GPU): inference-only evaluation of the three checkpoints
# ---------------------------------------------------------------------------------------------------------------
def _eval_job(approval: dict) -> str:
    job_start = time.monotonic()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing a CPU substitution")
    device_props = torch.cuda.get_device_properties(0)
    if "A100" not in device_props.name or device_props.total_memory < 75 * 2**30:
        raise RuntimeError(f"expected A100-80GB, got {device_props.name}")
    region = os.environ.get("MODAL_REGION", "")
    if not region.lower().startswith("us"):
        raise RuntimeError(f"execution location {region!r} is not a United States region; refusing to run")
    require_plan_approval("eval", approval)
    if approval.get("execution_sources") != execution_sources(Path("/repo")):
        raise PermissionError("remote execution sources differ from the signed binding")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}:
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG missing or not deterministic")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from rina.data.learning import fast
    from rina.data.learning.packing import pack
    from rina.data.learning.tokenizer import Tokenizer
    from rina.training import f3_eval
    from rina.training.f3a import EvalSet

    snapshot, tokenizer_dir = Path("/vol/snapshots") / SNAPSHOT_ID, Path("/vol/tokenizers") / TOKENIZER_NAME
    manifest_sha = _sha(snapshot / "manifest.json")
    if manifest_sha != approval.get("snapshot_manifest_sha256") or _sha(
        tokenizer_dir / "manifest.json"
    ) != approval.get("tokenizer_manifest_sha256"):
        raise PermissionError("snapshot or tokenizer differs from the signed binding")
    train_docs = fast.verified_rows(snapshot, "train")
    validation_docs = fast.verified_rows(
        snapshot, "validation"
    )  # the test split is never packed, tokenized or evaluated
    tok = fast.CachedTokenizer(Tokenizer(tokenizer_dir, snapshot))
    domains = fast.domain_map([*train_docs, *validation_docs])
    eval_set = EvalSet("validation", list(pack(validation_docs, tok, 512)), tok, validation_docs, domains, "cuda")

    out_root = Path("/vol/eval") / EVAL_ROOT
    out_root.mkdir(parents=True, exist_ok=True)
    result: dict = {"gpu": device_props.name, "torch": str(torch.__version__), "cuda": str(torch.version.cuda), "modal_region": region, "arms": {}, "evaluation_set": eval_set.summary()}  # fmt: skip
    for arm in ARMS:
        elapsed = time.monotonic() - job_start
        if elapsed + CHECKPOINT_BUDGET_S + STARTUP_RESERVE_S > JOB_DEADLINE_S:
            result["arms"][arm] = {"status": "not_started", "reason": f"job elapsed {elapsed:.0f} s; deadline margin"}
            continue
        entry: dict = {}
        started = time.monotonic()
        try:
            cfg = json.loads((Path("/repo") / CONFIG_DIR / f"{arm}.json").read_text(encoding="utf-8"))
            model, step, _ = f3_eval.load_model(
                Path("/vol/checkpoints/rina-f3a-20261210") / arm / "checkpoint.pt",
                cfg["model"],
                "cuda",
                expected_sha256=approval["checkpoints"][arm]["checkpoint_sha256"],
            )
            if step != 1000:
                raise ValueError(f"checkpoint step {step} != 1000")
            entry = f3_eval.evaluate_checkpoint(model, eval_set, tok, validation_docs, domains, "cuda", recorded_final_ce=approval["checkpoints"][arm]["validation_ce_at_1000"], budget_s=CHECKPOINT_BUDGET_S)  # fmt: skip
            entry["status"] = "completed" if entry["gates_ok"] else "gate_failed"
            del model
        except BaseException as exc:  # record and continue; never mask
            entry["status"] = "failed"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["traceback"] = traceback.format_exc()
        entry["wall_seconds"] = time.monotonic() - started
        (out_root / f"{arm}.json").write_text(serialize_result(entry) + "\n", encoding="utf-8")
        eval_volume.commit()
        result["arms"][arm] = entry
        torch.cuda.empty_cache()
    result["job_wall_seconds"] = time.monotonic() - job_start
    return serialize_result(result)


@app.function(
    image=gpu_image,
    gpu=GPU_ID_A100_80GB,
    region=REGION,
    cpu=(2.0, 2.0),
    memory=(8192, 8192),
    timeout=PLANS["eval"].timeout_s,
    startup_timeout=180,
    scaledown_window=2,
    retries=0,
    max_containers=1,
    volumes={
        "/vol/checkpoints": checkpoints_ro,
        "/vol/snapshots": snapshots_ro,
        "/vol/tokenizers": tokenizers_ro,
        "/vol/eval": eval_volume,
    },
    block_network=True,
)
def eval_remote(authorization_json: str) -> str:
    return _eval_job(json.loads(authorization_json))


# ---------------------------------------------------------------------------------------------------------------
# Local entrypoints (Modal client only, no torch)
# ---------------------------------------------------------------------------------------------------------------
def _launch(key: str, remote_fn, authorization: str) -> None:
    approval = load_approval(Path(authorization))
    require_plan_approval(key, approval)
    problems = check_bindings(approval, _REPO)
    if problems:
        raise PermissionError("; ".join(problems))
    out_dir = _REPO / RESULT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = json.loads(remote_fn.remote(json.dumps(approval, sort_keys=True)))
    except BaseException as exc:
        note = {
            "key": key,
            "error": f"{type(exc).__name__}: {exc}",
            "instruction": "results of finished checkpoints are on volume nz-eval; do not rerun blindly",
        }
        (out_dir / f"{key}-transfer-failure.json").write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
        print("REMOTE FAILURE:", json.dumps(note))
        raise SystemExit(3) from exc
    (out_dir / f"{key}.json").write_text(
        json.dumps(git_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    statuses = {n: e.get("status") for n, e in result.get("arms", {}).items()}
    print(json.dumps(statuses, indent=2))
    if key == "hf_save" and not result.get("all_ok"):
        raise SystemExit("NOT CLEAN: HF checkpoint save did not verify")
    if key == "eval" and any(s != "completed" for s in statuses.values()):
        raise SystemExit(f"NOT CLEAN: {statuses}")


@app.local_entrypoint()
def save_hf(authorization: str) -> None:
    _launch("hf_save", hf_save_remote, authorization)


@app.local_entrypoint()
def evaluate(authorization: str) -> None:
    _launch("eval", eval_remote, authorization)
