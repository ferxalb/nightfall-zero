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
IMAGE_VERSION = "2026-12-02.f2.1"  # pinned SentencePiece acceptance image

STARTUP_TIMEOUT_S = 180
THRESHOLDS_REL = "research/foundation/bf16_thresholds.json"

app = modal.App(APP_NAME, include_source=False)

# Built from uv.lock (frozen): the lockfile, not a pip range, determines every package version.
# Validation sources are explicit mounts; no project installation or automatic source discovery is required.
_REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")


def _build_image(apt: tuple[str, ...] = ()):
    """The lock-governed image. ``apt=()`` is the shared image exactly as before; the A0-deep image adds ``gcc``
    (the Triton launcher that torch.compile builds needs a C compiler) as a separate, independently built image."""
    base = modal.Image.debian_slim(python_version="3.11")
    if apt:
        base = base.apt_install(*apt)
    image = (
        base.uv_sync(
            str(_REPO),
            extras=["neural", "dev", "tokenizer", "scale"],
            frozen=True,
            extra_options="--no-install-project",
        )
        .run_commands("rm -f /.uv/pyproject.toml /.uv/uv.lock")  # build inputs; runtime copies live only in /repo
        .env({"NZ_IMAGE_VERSION": IMAGE_VERSION, "PYTHONHASHSEED": "0", "PYTHONPATH": "/repo/src:/repo",
              "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
        .workdir("/repo")
    )
    # One explicit destination per source/resource. The digest and mount exclusions share this contract.
    # No add_local_python_source: it resolves local installations and duplicates packages under /root.
    for directory in (*checks.SOURCE_DIRS, *checks.EVIDENCE_DIRS):
        image = image.add_local_dir(_REPO / directory, f"/repo/{directory}", ignore=checks.source_ignored)
    for resource in checks.SOURCE_FILES:
        image = image.add_local_file(_REPO / resource, f"/repo/{resource}")
    return image


if modal.is_local():
    image = _build_image()
    a0_image = _build_image(("gcc",))
else:  # module launcher imports /repo/infra/modal/app.py; image is already built
    image = modal.Image.debian_slim(python_version="3.11")
    a0_image = image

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
        cpu=(plan.cpu_cores, plan.cpu_cores),
        memory=(int(plan.memory_gib * 1024), int(plan.memory_gib * 1024)),
        timeout=plan.timeout_s,
        scaledown_window=2,  # minimize billed idle time for one-shot validation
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


@_fn("gpu_growth_integrity")
def gpu_growth_integrity_remote(expected_source_sha256: str | None = None) -> dict:
    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before CUDA init: deterministic cuBLAS
    import torch

    from infra.modal import growth_gate

    src = checks.verify_source(Path("/repo"), expected_source_sha256)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    hw = checks.plain(checks.gpu_hardware(allow_bf16=False))
    env = checks.plain(checks.env_report())
    return {"source_tree": src, "hardware": hw, "environment": env, "result": checks.plain(growth_gate.run("cuda"))}


@_fn("gpu_f5_profile")
def gpu_f5_profile_remote(expected_source_sha256: str | None = None) -> dict:
    import torch

    from infra.modal import f5_profile

    src = checks.verify_source(Path("/repo"), expected_source_sha256)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    hw = checks.plain(checks.gpu_hardware(allow_bf16=False))
    env = checks.plain(checks.env_report())
    return {"source_tree": src, "hardware": hw, "environment": env, "result": checks.plain(f5_profile.run("cuda"))}


@_fn("gpu_a0_deep", image=a0_image)
def gpu_a0_deep_remote(expected_source_sha256: str | None = None) -> dict:
    import torch

    from infra.modal import a0_deep

    src = checks.verify_source(Path("/repo"), expected_source_sha256)
    torch.backends.cuda.matmul.allow_tf32 = False  # every arm sets its own precision; FP32 between arms
    torch.backends.cudnn.allow_tf32 = False
    hw = checks.plain(checks.gpu_hardware(allow_bf16=True))  # BF16 arms: the BF16 kernel smoke test must pass too
    env = checks.plain(checks.env_report())
    return {"source_tree": src, "hardware": hw, "environment": env, "result": checks.plain(a0_deep.run("cuda"))}


RESULT_DIRS = {"gpu_f5_profile": "research/f5/results", "gpu_a0_deep": "research/first-intelligence/a0/results"}  # default research/f4/results (F4-00-R evidence)


def _save_result(job: str, source_sha256: str, payload: dict) -> Path:
    """Versioned JSON evidence of one run (F4-00-R): research/f4/results/<job>-<tree12>-<UTC>.json, never overwritten.
    Not in the source tree digest (only checks.F4_EVIDENCE_FILES are), so writing it changes no binding."""
    import json
    from datetime import UTC, datetime

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = _REPO / RESULT_DIRS.get(job, "research/f4/results") / f"{job}-{source_sha256[:12]}-{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:  # exclusive create: append-only evidence
        record = {"job": job, "plan_sha256": JOBS[job].digest(), "source_tree_sha256": source_sha256, **payload}
        json.dump(record, f, indent=1)
    print(f"evidence: {out}")
    return out


def _run_recorded(job: str, fn, local_sha256: str) -> dict:
    """Run ``fn.remote`` and record the outcome as JSON whether it passes or fails (the failure is re-raised)."""
    import json

    try:
        result = fn.remote(local_sha256)
    except Exception as exc:
        text = str(exc)
        try:
            detail = json.loads(text[text.index("{") :])
        except ValueError:
            detail = {"error": text}
        _save_result(job, local_sha256, {"ok": False, "exception": type(exc).__name__, "detail": detail})
        raise
    _save_result(job, local_sha256, {"ok": True, "result": result})
    return result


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
        result = _run_recorded(job, cpu_test_suite_remote, local["sha256"])
        assert result["source_tree"]["sha256"] == local["sha256"]  # noqa: S101
        print(json.dumps({k: v for k, v in result.items() if k not in ("pytest_stdout", "junit_xml")}, indent=2))
    elif job == "gpu_f5_profile":
        import json

        local = checks.source_digest(_REPO)
        approved = json.loads(Path(authorization).read_text()).get("source_tree_sha256")
        if approved != local["sha256"]:  # F5 A0 REQUIRES a tree binding
            raise PermissionError(f"source tree {local['sha256']} differs from the approved {approved}")
        result = _run_recorded(job, gpu_f5_profile_remote, local["sha256"])
        assert result["source_tree"]["sha256"] == local["sha256"]  # noqa: S101
        print(json.dumps({"hardware": result["hardware"], "rows": result["result"]["rows"]}, indent=2))
    elif job == "gpu_a0_deep":
        import json

        from infra.modal import a0_deep_plan

        local = checks.source_digest(_REPO)
        a0_deep_plan.require_plan_approval(Path(authorization), local["sha256"])  # signed, tree-bound, within USD 1.00
        result = _run_recorded(job, gpu_a0_deep_remote, local["sha256"])
        assert result["source_tree"]["sha256"] == local["sha256"]  # noqa: S101
        print(json.dumps({"hardware": result["hardware"], "summary": result["result"]["summary"]}, indent=2))
    elif job == "gpu_growth_integrity":
        import json

        local = checks.source_digest(_REPO)
        approved = json.loads(Path(authorization).read_text()).get("source_tree_sha256")
        if approved != local["sha256"]:  # this job REQUIRES a tree binding
            raise PermissionError(f"source tree {local['sha256']} differs from the approved {approved}")
        result = _run_recorded(job, gpu_growth_integrity_remote, local["sha256"])
        assert result["source_tree"]["sha256"] == local["sha256"]  # noqa: S101
        summary = {k: result[k] for k in ("hardware", "environment")} | {"ok": result["result"]["ok"]}
        print(json.dumps(summary, indent=2))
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


@_fn('gpu_f2_acceptance')
def gpu_f2_acceptance_remote(expected_source_sha256: str) -> dict:
    import os
    import subprocess
    import sys
    import tempfile
    import torch
    src = checks.verify_source(Path('/repo'), expected_source_sha256)
    hardware = checks.gpu_hardware(allow_bf16=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env = {**os.environ, 'F2_TEST_DEVICE': 'cuda', 'RINA_REQUIRE_TORCH': '1',
           'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}
    xml = Path(tempfile.gettempdir()) / 'f2-gpu-junit.xml'
    proc = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                           '-rs', f'--junitxml={xml}', 'tests/unit/test_f2_learning.py'],
                          capture_output=True, text=True, env=env, timeout=240)
    summary = checks.summarize_junit(xml.read_text())
    if proc.returncode or summary['skipped'] or summary['failed']:
        raise RuntimeError(proc.stdout + proc.stderr)
    from rina.architecture.config import FoundationConfig
    from rina.training.step import build, train_step
    cfg = FoundationConfig(expert_backend='grouped', grouped_select='index', grouped_layout='v2',
                           temporal_backend='chunk_wy', chunk_size=64, train_seq_len=512)
    model, opt = build(cfg, device='cuda')
    parameters = sum(p.numel() for p in model.parameters())
    assert parameters == 5575944
    ids = torch.randint(2, 8192, (64, 512), device='cuda')  # test tensors only
    valid = torch.ones_like(ids, dtype=torch.bool)
    reset = torch.zeros_like(valid); reset[:, 0] = True; reset[:, 257] = True
    valid[-1, 500:] = False
    norms = []
    def guard(m):
        norms.append(float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)))
    result = train_step(model, opt, [(ids,valid,reset)], loss_impl='ignore_index', before_optimizer=guard)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    return checks.plain(dict(source_tree=src, hardware=hardware, parameters=parameters,
        pytest_stdout=proc.stdout, pytest_stderr=proc.stderr, summary=summary,
        canonical_step={k:float(result[k]) for k in ('ce','balance','loss','supervised_tokens')},
        gradient_norms=norms, tf32=False, precision='fp32'))


@app.local_entrypoint()
def f2_acceptance(job: str, authorization: str, output: str) -> None:
    import json
    if job not in ('cpu_test_suite','gpu_f2_acceptance'):
        raise ValueError('F2 acceptance job only')
    require_authorization(JOBS[job], Path(authorization))
    approved = json.loads(Path(authorization).read_text())
    source = checks.verify_source(_REPO, approved['source_tree_sha256'])
    fn = cpu_test_suite_remote if job == 'cpu_test_suite' else gpu_f2_acceptance_remote
    result = fn.remote(source['sha256'])
    Path(output).write_text(json.dumps(result, indent=2) + '\n')
