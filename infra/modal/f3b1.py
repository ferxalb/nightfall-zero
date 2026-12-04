# ruff: noqa: E501
"""F3-B1 continued pretraining on Modal (NOT LAUNCHED; needs owner-signed authorizations, see research/f3b1/protocol.md).

    modal run -m infra.modal.f3b1::preflight --authorization research/f3b1/preflight-authorization.json   # CPU only
    modal run -m infra.modal.f3b1::train     --authorization research/f3b1/authorization.json --seed 20261210  # one A100-80GB per seed
    modal run -m infra.modal.f3b1::sample    --authorization research/f3b1/authorization.json               # nucleus-sampling diagnostic

Guarantees (checkable in this file): F3-A checkpoints, snapshots and tokenizer are mounted READ-ONLY; GPU jobs have no network; every output goes to a NEW
path of the new volume ``nz-f3b1`` (``exist_ok=False``: nothing is overwritten); checkpoints are hashed before and after; the test split is never loaded;
no Hugging Face upload happens anywhere; remote functions return ONE JSON string; generated text stays on the volume (``git_safe``).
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
from infra.modal.f3a_plan import CONFIG_DIR as F3A_CONFIG_DIR
from infra.modal.f3a_plan import REGION
from infra.modal.f3b1_plan import (
    ACTION_PREFLIGHT,
    ACTION_TRAIN,
    ACTIVE_ARMS,
    APP_NAME,
    EVAL_VOLUME,
    F3A_CHECKPOINT_ROOT,
    OUTPUT_ROOT_PREFIX,
    PLANS,
    PROTOCOL,
    SEEDS,
    TRAIN_SEED,
    execution_sources,
    load_approval,
    plan_digests,
    recorded_f3a,
    require_plan_approval,
    stage_totals,
)
from infra.modal.plan import GPU_ID_A100_80GB

SNAPSHOT_OLD = "1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb"
TOKENIZER_NAME = "tokenizer-bpe8192-f3"
CONFIG_ROOT = "configs/f3b1"
RESULT_DIR = "research/f3b1/results"
ARM_ORDER = ("c-mix", "c-old", "f-short", "f-spread", "f-restart")
JOB_DEADLINE_S = 1300.0  # internal; provider timeout 1500 s (two arms)
SAMPLING_DEADLINE_S = 1800.0
STARTUP_RESERVE_S = 60.0
ARM_SECONDS_PER_UPDATE = 0.25  # conservative vs the measured 0.139-0.189 s per update (F3-A), used only to decide whether another arm may start

IMAGE_ENV = {
    "NZ_IMAGE_VERSION": "2026-12-05.f3b1", "PYTHONHASHSEED": "0", "PYTHONPATH": "/repo/src:/repo", "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}  # fmt: skip

app = modal.App(APP_NAME, include_source=False)
_REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")


def _mount(img):
    for directory in ("src", "infra"):
        img = img.add_local_dir(_REPO / directory, f"/repo/{directory}")
    for rel in (F3A_CONFIG_DIR, CONFIG_ROOT):
        if (_REPO / rel).is_dir():
            img = img.add_local_dir(_REPO / rel, f"/repo/{rel}")
    for rel in (PROTOCOL, "research/f3a/results"):
        p = _REPO / rel
        img = img.add_local_dir(p, f"/repo/{rel}") if p.is_dir() else img.add_local_file(p, f"/repo/{rel}")
    return img


if modal.is_local():
    gpu_image = _mount(
        modal.Image.debian_slim(python_version="3.11")
        .uv_sync(str(_REPO), extras=["neural", "tokenizer"], frozen=True, extra_options="--no-install-project")
        .run_commands("rm -f /.uv/pyproject.toml /.uv/uv.lock")
        .env(IMAGE_ENV)
        .workdir("/repo")
    )
    cpu_image = _mount(
        modal.Image.debian_slim(python_version="3.11")
        .uv_sync(str(_REPO), extras=["neural", "tokenizer"], frozen=True, extra_options="--no-install-project")
        .run_commands("rm -f /.uv/pyproject.toml /.uv/uv.lock")
        .pip_install(
            "numpy==2.2.6"
        )  # the duplicate audit needs NumPy; it is not in uv.lock (same as the CI validation job)
        .env(IMAGE_ENV)
        .workdir("/repo")
    )
else:
    gpu_image = cpu_image = modal.Image.debian_slim(python_version="3.11")

checkpoints_ro = modal.Volume.from_name("nz-checkpoints").read_only()
snapshots_ro = modal.Volume.from_name("nz-snapshots").read_only()
tokenizers_ro = modal.Volume.from_name("nz-tokenizers").read_only()
out_volume = modal.Volume.from_name(EVAL_VOLUME, create_if_missing=True)  # the only writable volume (new)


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
    """Copy without prompt/generated text or token ids (corpus-derived text never goes to Git; the full items stay on the private volume)."""
    out = json.loads(json.dumps(result))
    for entry in out.get("checkpoints", {}).values():
        for mode in ("greedy", "nucleus"):
            for item in (entry.get(mode) or {}).get("items", []):
                item["prompt_sha256"] = hashlib.sha256(json.dumps(item.get("prompt_ids")).encode()).hexdigest()
                item["generated_text_sha256"] = hashlib.sha256(str(item.get("generated_text")).encode()).hexdigest()
                for key in TEXT_KEYS:
                    item.pop(key, None)
    return out


def config_digests(root: Path, tag: str) -> dict[str, str]:
    return {p.stem: _sha(p) for p in sorted((root / CONFIG_ROOT / tag).glob("f3b1-*.json"))}


def check_bindings(approval: dict, root: Path) -> list[str]:
    problems = []
    plans = approval.get("plans") or {}
    if not plans or any(plan_digests().get(k) != v for k, v in plans.items()):
        problems.append("plan digests differ from the authorization")
    if approval.get("execution_sources") != execution_sources(root):
        problems.append("execution-source digests differ from the authorization")
    if approval.get("snapshot_old") != SNAPSHOT_OLD or not approval.get("snapshot_new"):
        problems.append("authorization does not bind both snapshots")
    if approval.get("action") == ACTION_TRAIN:
        if approval.get("configs") != config_digests(root, approval.get("tag", "")) or not approval.get("configs"):
            problems.append("config digests differ from the authorization")
        if approval.get("f3a_checkpoints") != recorded_f3a(root):
            problems.append("F3-A checkpoint records differ from the committed evidence")
    if REGION != ["us"]:
        problems.append("execution region is not the broad United States region")
    return problems


def preflight(authorization: str, action: str = ACTION_TRAIN) -> None:
    """CI/launch preflight: no GPU, no Modal call."""
    approval = load_approval(authorization)
    keys = ("preflight",) if action == ACTION_PREFLIGHT else tuple(k for k in PLANS if k != "preflight")
    for key in keys:
        require_plan_approval(action, key, approval)
    problems = check_bindings(approval, _REPO)
    for rel in execution_sources(_REPO):
        if rel.endswith(".py"):
            py_compile.compile(str(_REPO / rel), doraise=True, cfile=None)
    if problems:
        raise SystemExit("PREFLIGHT FAILED: " + "; ".join(problems))
    print("PREFLIGHT OK:", json.dumps(stage_totals(action)), "limit", approval["spend_limit_usd"])


def _check_host(torch) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing a CPU substitution")
    props = torch.cuda.get_device_properties(0)
    if "A100" not in props.name or props.total_memory < 75 * 2**30:
        raise RuntimeError(f"expected A100-80GB, got {props.name}")
    region = os.environ.get("MODAL_REGION", "")
    if not region.lower().startswith("us"):
        raise RuntimeError(f"execution location {region!r} is not a United States region; refusing to run")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {"gpu": props.name, "torch": str(torch.__version__), "cuda": str(torch.version.cuda), "modal_region": region}


def _inputs(approval: dict):
    snaps, tok = Path("/vol/snapshots"), Path("/vol/tokenizers") / TOKENIZER_NAME
    old, new = snaps / approval["snapshot_old"], snaps / approval["snapshot_new"]
    if _sha(old / "manifest.json") != approval.get("snapshot_old_manifest_sha256") or _sha(new / "manifest.json") != approval.get("snapshot_new_manifest_sha256") or _sha(tok / "manifest.json") != approval.get("tokenizer_manifest_sha256"):  # fmt: skip
        raise PermissionError("snapshots or tokenizer differ from the signed binding")
    return old, new, tok


# ---------------------------------------------------------------------------------------------------------------
# Stage 1 (CPU): pools, disjointness proof, exposure design, arm configs
# ---------------------------------------------------------------------------------------------------------------
def _preflight_job(approval: dict) -> str:
    require_plan_approval(ACTION_PREFLIGHT, "preflight", approval)
    if approval.get("execution_sources") != execution_sources(Path("/repo")):
        raise PermissionError("remote execution sources differ from the signed binding")
    from rina.training import f3b1, f3b1_design

    old, new, tok = _inputs(approval)
    f3a = recorded_f3a(Path("/repo"))
    result: dict = {
        "tag": approval["tag"],
        "snapshot_old": approval["snapshot_old"],
        "snapshot_new": approval["snapshot_new"],
        "seeds": {},
    }
    out_root = Path("/vol/f3b1") / f"{OUTPUT_ROOT_PREFIX}-{approval['tag']}" / "preflight"
    out_root.mkdir(parents=True, exist_ok=False)
    disjoint = None
    configs: dict = {}
    for seed in SEEDS:
        base = json.loads((Path("/repo") / F3A_CONFIG_DIR / f"f1-s{seed}.json").read_text(encoding="utf-8"))
        pools = f3b1.pools_supervised(old, new, tok, base["model"]["train_seq_len"], seed)
        if (
            disjoint is None
        ):  # document-level: all train and validation documents of both snapshots (the test split is never loaded)
            from rina.data.learning import fast

            old_docs = pools["old_docs"] + fast.verified_rows(old, "validation")
            new_docs = pools["new_docs"] + fast.verified_rows(new, "validation")
            disjoint = f3b1_design.prove_pools_disjoint(old_docs, new_docs)
            disjoint_sha = hashlib.sha256(json.dumps(disjoint, sort_keys=True).encode()).hexdigest()
            result["disjointness"] = {**disjoint, "sha256": disjoint_sha}
        arm_f3a = f3a[f"f1-s{seed}"]
        d = f3b1_design.design(pools["new"], pools["old"], seed, arm_f3a["supervised_exposures"])
        result["seeds"][str(seed)] = {k: d[k] for k in ("updates_continuation", "matching", "gates", "gates_ok", "sha256")} | {"arms": {n: {k: a[k] for k in ("updates", "init", "phases", "new_per_batch", "plan_sha256", "expected_exposure")} for n, a in d["arms"].items()}}  # fmt: skip
        for arm in d["arms"]:
            record = {
                "checkpoint_sha256": arm_f3a["checkpoint_sha256"],
                "validation_ce_at_1000": arm_f3a["validation_ce_at_1000"],
            }
            configs[f"f3b1-{arm}-s{seed}"] = f3b1_design.arm_config(base, d, arm, record, disjoint_sha)
        result["seeds"][str(seed)]["pool_rows"] = {"old": len(pools["old"]), "new": len(pools["new"])}
        result["seeds"][str(seed)]["pool_supervised"] = {"old": sum(pools["old"]), "new": sum(pools["new"])}
    result["configs"] = configs
    result["all_gates_ok"] = all(v["gates_ok"] for v in result["seeds"].values()) and disjoint["ok"]
    (out_root / "preflight.json").write_text(serialize_result(result) + "\n", encoding="utf-8")
    out_volume.commit()
    return serialize_result(result)


@app.function(
    image=cpu_image, cpu=(4.0, 4.0), memory=(16384, 16384), timeout=PLANS["preflight"].timeout_s, startup_timeout=180, scaledown_window=2, retries=0, max_containers=1,
    volumes={"/vol/snapshots": snapshots_ro, "/vol/tokenizers": tokenizers_ro, "/vol/f3b1": out_volume}, block_network=True,
)  # fmt: skip
def preflight_remote(authorization_json: str) -> str:
    return _preflight_job(json.loads(authorization_json))


# ---------------------------------------------------------------------------------------------------------------
# Stage 2 (GPU): five arms of one seed
# ---------------------------------------------------------------------------------------------------------------
def _train_job(approval: dict, seed: int) -> str:
    job_start = time.monotonic()
    import torch

    host = _check_host(torch)
    require_plan_approval(ACTION_TRAIN, f"train_{seed}", approval)
    if approval.get("execution_sources") != execution_sources(Path("/repo")):
        raise PermissionError("remote execution sources differ from the signed binding")
    from rina.training import f3b1

    old, new, tok = _inputs(approval)
    root = Path("/vol/f3b1") / f"{OUTPUT_ROOT_PREFIX}-{approval['tag']}"
    ckpt = Path("/vol/checkpoints") / F3A_CHECKPOINT_ROOT / f"f1-s{seed}" / "checkpoint.pt"
    auth_path = Path("/tmp/f3b1-authorization.json")  # noqa: S108 - container-local scratch
    auth_path.write_text(json.dumps(approval, sort_keys=True), encoding="utf-8")
    protected_before = _sha(ckpt)
    result: dict = {**host, "seed": seed, "f3a_checkpoint_sha256_before": protected_before, "arms": {}}
    for arm in (a for a in ARM_ORDER if a in ACTIVE_ARMS):  # amendment 1: deferred arms are never run
        name = f"f3b1-{arm}-s{seed}"
        cfg_path = Path("/repo") / CONFIG_ROOT / approval["tag"] / f"{name}.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        need = cfg["updates"] * ARM_SECONDS_PER_UPDATE + STARTUP_RESERVE_S
        elapsed = time.monotonic() - job_start
        if elapsed + need > JOB_DEADLINE_S:
            result["arms"][arm] = {
                "status": "not_started",
                "reason": f"job elapsed {elapsed:.0f} s; needs ~{need:.0f} s before the deadline",
            }
            continue
        started = time.monotonic()
        try:
            summary = f3b1.run_arm(
                cfg_path,
                old,
                new,
                tok,
                root / arm / f"s{seed}",
                auth_path,
                init_checkpoint=ckpt if cfg["init"] == "f3a-checkpoint" else None,
            )
            entry = {
                "status": "completed" if summary["exposure"]["matches_plan_accounting"] else "accounting_mismatch",
                "summary": summary,
            }
        except BaseException as exc:  # record and continue; never mask
            entry = {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        entry["wall_seconds"] = time.monotonic() - started
        (root / arm).mkdir(parents=True, exist_ok=True)
        (root / arm / f"s{seed}.result.json").write_text(serialize_result(entry) + "\n", encoding="utf-8")
        out_volume.commit()
        result["arms"][arm] = entry
        torch.cuda.empty_cache()
    result["f3a_checkpoint_sha256_after"] = _sha(ckpt)
    result["f3a_checkpoint_unchanged"] = (
        result["f3a_checkpoint_sha256_after"]
        == protected_before
        == approval["f3a_checkpoints"][f"f1-s{seed}"]["checkpoint_sha256"]
    )
    result["job_wall_seconds"] = time.monotonic() - job_start
    return serialize_result(result)


def _train_decorator(seed: int):
    return app.function(
        image=gpu_image, gpu=GPU_ID_A100_80GB, region=REGION, cpu=(2.0, 2.0), memory=(8192, 8192), timeout=TRAIN_SEED[seed].timeout_s, startup_timeout=180,
        scaledown_window=2, retries=0, max_containers=1,
        volumes={"/vol/checkpoints": checkpoints_ro, "/vol/snapshots": snapshots_ro, "/vol/tokenizers": tokenizers_ro, "/vol/f3b1": out_volume},
        block_network=True,
    )  # fmt: skip


@_train_decorator(20261210)
def train_20261210_remote(authorization_json: str) -> str:
    return _train_job(json.loads(authorization_json), 20261210)


@_train_decorator(20261211)
def train_20261211_remote(authorization_json: str) -> str:
    return _train_job(json.loads(authorization_json), 20261211)


@_train_decorator(20261212)
def train_20261212_remote(authorization_json: str) -> str:
    return _train_job(json.loads(authorization_json), 20261212)


train_remote = {20261210: train_20261210_remote, 20261211: train_20261211_remote, 20261212: train_20261212_remote}


# ---------------------------------------------------------------------------------------------------------------
# Stage 2b (GPU): nucleus-sampling diagnostic on the F3-A and the continued (C-mix) checkpoints
# ---------------------------------------------------------------------------------------------------------------
def _sampling_job(approval: dict) -> str:
    job_start = time.monotonic()
    import torch

    host = _check_host(torch)
    require_plan_approval(ACTION_TRAIN, "sampling", approval)
    if approval.get("execution_sources") != execution_sources(Path("/repo")):
        raise PermissionError("remote execution sources differ from the signed binding")
    from rina.data.learning import fast
    from rina.data.learning.tokenizer import Tokenizer
    from rina.training import f3_eval, f3_sampling

    old, _, tok_dir = _inputs(approval)
    old_train = fast.verified_rows(old, "train")
    validation = fast.verified_rows(old, "validation")
    tok = fast.CachedTokenizer(Tokenizer(tok_dir, old))
    domains = fast.domain_map([*old_train, *validation])
    prompts = f3_eval.generation_prompts(validation, tok, domains)
    root = Path("/vol/f3b1") / f"{OUTPUT_ROOT_PREFIX}-{approval['tag']}"
    out_dir = root / "sampling"
    out_dir.mkdir(parents=True, exist_ok=False)
    targets = []
    for seed in SEEDS:
        arm = f"f1-s{seed}"
        targets.append((f"f3a-{arm}", Path("/vol/checkpoints") / F3A_CHECKPOINT_ROOT / arm / "checkpoint.pt", approval["f3a_checkpoints"][arm]["checkpoint_sha256"], f"f3b1-f1-s{seed}-f3a", seed))  # fmt: skip
        mix = root / "c-mix" / f"s{seed}" / "checkpoint.pt"
        mix_status = root / "c-mix" / f"s{seed}" / "status.json"
        if mix.is_file() and mix_status.is_file():
            targets.append(
                (f"c-mix-s{seed}", mix, json.loads(mix_status.read_text())["checkpoint_sha256"], f"c-mix-{seed}", seed)
            )
    result: dict = {**host, "prompts": len(prompts), "checkpoints": {}}
    units = []
    for label, path, sha, _tag, seed in targets:
        if time.monotonic() - job_start + 300.0 + STARTUP_RESERVE_S > SAMPLING_DEADLINE_S:
            result["checkpoints"][label] = {"status": "not_started", "reason": "deadline margin"}
            continue
        started = time.monotonic()
        try:
            cfg = json.loads((Path("/repo") / F3A_CONFIG_DIR / f"f1-s{seed}.json").read_text(encoding="utf-8"))
            model, step, weights = f3_eval.load_model(path, cfg["model"], "cuda", expected_sha256=sha)
            greedy = f3_eval.generation_study(model, prompts, tok, "cuda")
            nucleus = f3_sampling.sampling_study(model, prompts, tok, "cuda")
            if f3_eval.weights_sha256(model) != weights:
                raise RuntimeError("weights changed during sampling")
            entry = {"status": "completed" if nucleus["reproducible_two_runs"] else "not_reproducible", "step": step, "weights_sha256": weights, "greedy": greedy, "nucleus": nucleus, "nucleus_aggregate": f3_sampling.aggregate(nucleus)}  # fmt: skip
            units += [{"arm": label, "mode": "greedy", "seed": 0, "document_id": i["document_id"], "domain": i["domain"], "prompt_text": i["prompt_text"], "generated_text": i["generated_text"]} for i in greedy["items"]]  # fmt: skip
            units += [{"arm": label, "mode": "nucleus", "seed": i["seed"], "document_id": i["document_id"], "domain": i["domain"], "prompt_text": i["prompt_text"], "generated_text": i["generated_text"]} for i in nucleus["items"]]  # fmt: skip
            del model
        except BaseException as exc:
            entry = {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        entry["wall_seconds"] = time.monotonic() - started
        (out_dir / f"{label}.json").write_text(serialize_result(entry) + "\n", encoding="utf-8")
        out_volume.commit()
        result["checkpoints"][label] = entry
        torch.cuda.empty_cache()
    sheet, key = f3_sampling.rating_sheet(units)
    (out_dir / "rating-sheet.json").write_text(f3_sampling.dumps(sheet) + "\n", encoding="utf-8")
    (out_dir / "rating-key.json").write_text(
        f3_sampling.dumps(key) + "\n", encoding="utf-8"
    )  # kept apart from the sheet, never shown to raters
    out_volume.commit()
    result["rating_items"] = len(sheet)
    result["job_wall_seconds"] = time.monotonic() - job_start
    return serialize_result(result)


@app.function(
    image=gpu_image, gpu=GPU_ID_A100_80GB, region=REGION, cpu=(2.0, 2.0), memory=(8192, 8192), timeout=PLANS["sampling"].timeout_s, startup_timeout=180,
    scaledown_window=2, retries=0, max_containers=1,
    volumes={"/vol/checkpoints": checkpoints_ro, "/vol/snapshots": snapshots_ro, "/vol/tokenizers": tokenizers_ro, "/vol/f3b1": out_volume}, block_network=True,
)  # fmt: skip
def sampling_remote(authorization_json: str) -> str:
    return _sampling_job(json.loads(authorization_json))


# ---------------------------------------------------------------------------------------------------------------
# Local entrypoints (Modal client only, no torch)
# ---------------------------------------------------------------------------------------------------------------
def _launch(action: str, key: str, remote_fn, authorization: str, out_name: str) -> dict:
    approval = load_approval(Path(authorization))
    require_plan_approval(action, key, approval)
    problems = check_bindings(approval, _REPO)
    if problems:
        raise PermissionError("; ".join(problems))
    out_dir = _REPO / RESULT_DIR / approval["tag"]
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{out_name}.json"
    if target.exists():
        raise FileExistsError(f"{target} exists; results are never overwritten (use a new tag)")
    try:
        result = json.loads(remote_fn.remote(json.dumps(approval, sort_keys=True)))
    except BaseException as exc:
        note = {
            "key": key,
            "error": f"{type(exc).__name__}: {exc}",
            "instruction": "finished arms are on volume nz-f3b1; do not rerun blindly",
        }
        (out_dir / f"{out_name}-transfer-failure.json").write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
        print("REMOTE FAILURE:", json.dumps(note))
        raise SystemExit(3) from exc
    target.write_text(json.dumps(git_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


@app.local_entrypoint()
def preflight_run(authorization: str) -> None:
    result = _launch(ACTION_PREFLIGHT, "preflight", preflight_remote, authorization, "preflight")
    tag = result["tag"]
    cfg_dir = _REPO / CONFIG_ROOT / tag
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for name, cfg in result["configs"].items():
        (cfg_dir / f"{name}.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"all_gates_ok": result["all_gates_ok"], "configs": len(result["configs"])}))
    if not result["all_gates_ok"]:
        raise SystemExit("NOT CLEAN: a preflight gate failed (reported, not repaired)")


@app.local_entrypoint()
def train(authorization: str, seed: int) -> None:
    result = _launch(ACTION_TRAIN, f"train_{seed}", train_remote[seed], authorization, f"train-{seed}")
    statuses = {a: e.get("status") for a, e in result["arms"].items()}
    print(json.dumps(statuses, indent=2))
    if any(s != "completed" for s in statuses.values()) or not result["f3a_checkpoint_unchanged"]:
        raise SystemExit(f"NOT CLEAN: {statuses}")


@app.local_entrypoint()
def sample(authorization: str) -> None:
    result = _launch(ACTION_TRAIN, "sampling", sampling_remote, authorization, "sampling")
    statuses = {a: e.get("status") for a, e in result["checkpoints"].items()}
    print(json.dumps(statuses, indent=2))
    if any(s != "completed" for s in statuses.values()):
        raise SystemExit(f"NOT CLEAN: {statuses}")
