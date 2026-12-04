"""Verification routines executed *inside* Modal jobs. Imports no cloud SDK.

They are plain functions so the logic is unit-testable locally (the torch ones
need torch). None of them trains a model, updates weights, or touches data.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET  # noqa: S405  (parses our own pytest junit output)
from pathlib import Path

REQUIRED_PACKAGES = ("torch", "pydantic", "pyyaml", "pyarrow", "pytest")
A100_80GB_MIN_BYTES = 75 * 2**30  # an A100-40GB reports ~40 GiB; 80 GB parts report ~79 GiB


SOURCE_DIRS = ("tests", "src", "infra", "scripts")
# Committed evidence the test-suite reads (read-only, hashed with the sources, shipped in the image). Added 2026-12-04 (F4-02 CPU fix): without
# them the image failed test_f3b_pyrepos / test_f3b_signatures / test_f3eval_plan with FileNotFoundError. No corpus text: manifests, frames, statuses.
EVIDENCE_DIRS = (
    "research/f3a/results",
    "research/f3b/frames",
    "research/f3b/license-evidence",
    "research/f3/corpus-20261203/admission/signed",
)
# F4 evidence the suite and the F4 plans read (F4-00-R, 2026-12-04). EXACTLY these files, never the research/f4
# directory: it also holds authorization files (signed and draft) that carry ``source_tree_sha256``, the digest of the
# tree they would then be part of (no fixed point). Files bound by a draft's own digests (execution_sources,
# manifest_sha256) are fine; files that bind the TREE digest are refused by source_manifest.
# tests/unit/test_infra_evidence.py pins this list to what infra.modal.f4_02_plan / f4_01_publish_plan read.
F4_SEEDS = (20261210, 20261211, 20261212)
F4_01_ARMS = (
    "a1_h1c_child_lr3e-4",
    "a1b_h1c_child_lr1e-3",
    "a2_subrouter_lr3e-4",
    "a2b_subrouter_lr1e-3",
    "a3_subrouter_explore_lr3e-4",
    "a3b_subrouter_explore_lr1e-3",
    "a4_global_replay_lr1e-4",
)
F4_EVIDENCE_FILES = (
    "research/f4/results/billing.json",
    *(f"research/f4/results/s{s}/f4-01-result.json" for s in F4_SEEDS),
    *(f"research/f4/results/s{s}/{arm}/integrity.json" for s in F4_SEEDS for arm in F4_01_ARMS),
    "research/f4/f4-02-authorization.draft.json",
    "research/f4/f4-01-publish-authorization.draft.json",
)
TREE_DIGEST_KEYS = ("source_tree_sha256",)  # a shipped file must never bind the digest of the tree that contains it
SOURCE_FILES = (
    "pyproject.toml",
    "uv.lock",
    "data/registry/sources.yaml",
    "configs/models/foundation.yaml",
    "configs/f2/first-learning.json",
    "configs/f2/pilot.json",
    "research/foundation/accounting.py",
    "research/foundation/init_report.py",
    "research/foundation/gpu/gpu_fp32_sweep.json",
    "research/foundation/bf16_thresholds.json",
    *F4_EVIDENCE_FILES,
)
_SKIP_PARTS = {"__pycache__", ".DS_Store"}


def source_ignored(path: Path) -> bool:
    """The exact same exclusion predicate is used for image mounts and digest enumeration."""
    return bool(_SKIP_PARTS & set(path.parts) or path.suffix == ".pyc" or ".egg-info" in path.as_posix())


def source_manifest(root: Path) -> dict[str, str]:
    """Enumerate every executable source and required resource once, without importing project code."""
    root = Path(root)
    paths = [root / f for f in SOURCE_FILES]
    for directory in (*SOURCE_DIRS, *EVIDENCE_DIRS):
        paths.extend(p for p in (root / directory).rglob("*") if p.is_file())
    manifest = {}
    for path in paths:
        rel = path.relative_to(root).as_posix()
        if source_ignored(Path(rel)):
            continue
        if rel in manifest:
            raise ValueError(f"duplicate source/resource: {rel}")
        data = path.read_bytes()
        if rel.startswith("research/") and rel.endswith(".json"):
            _refuse_tree_digest_binding(rel, data)
        manifest[rel] = hashlib.sha256(data).hexdigest()
    return dict(sorted(manifest.items()))


def _refuse_tree_digest_binding(rel: str, data: bytes) -> None:
    """Fail closed on a circular binding: a shipped evidence file recording the digest of the tree it is part of."""
    try:
        obj = json.loads(data)
    except ValueError:
        return
    if isinstance(obj, dict) and any(k in obj for k in TREE_DIGEST_KEYS):
        raise ValueError(
            f"{rel} binds the source-tree digest and cannot be part of that tree (circular); do not ship it"
        )


def source_digest(root: Path) -> dict:
    """SHA-256 over exactly the files the Modal image ships (path + per-file digest, sorted). Identical on the
    local tree and on /repo in the container, so a result can be bound to the exact source that was tested."""
    manifest = source_manifest(root)
    entries = [f"{rel}\0{digest}\n" for rel, digest in manifest.items()]
    return {"sha256": hashlib.sha256("".join(entries).encode()).hexdigest(), "files": len(entries)}


def verify_source(root: Path, expected_sha256: str | None) -> dict:
    """Fail unless the tree under ``root`` is the approved one; returns the digest for the evidence record."""
    d = source_digest(root)
    if expected_sha256 is not None and d["sha256"] != expected_sha256:
        raise RuntimeError(f"source tree {d['sha256']} != approved {expected_sha256}")
    return d


def plain(obj):
    """Round-trip through JSON so remote results contain only builtin types. Library types such as
    torch.__version__ (a str subclass) pickle by reference to their module and cannot be read by a client
    that lacks that library (run 2026-12-02: DeserializationError after a completed job)."""
    return json.loads(json.dumps(obj, default=str))


def env_report() -> dict:
    pkgs = {}
    for name in REQUIRED_PACKAGES:
        try:
            pkgs[name] = md.version(name)
        except md.PackageNotFoundError:
            pkgs[name] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": pkgs,
        "image_version": os.environ.get("NZ_IMAGE_VERSION"),
        "cpu_count": os.cpu_count(),
        "cpu_model": cpu_model(),
        "blas_env": {
            k: os.environ.get(k)
            for k in ("MKL_CBWR", "MKL_ENABLE_INSTRUCTIONS", "ATEN_CPU_CAPABILITY", "OMP_NUM_THREADS")
        },
    }


def cpu_model() -> str | None:
    """CPU model string (Linux). F4-00-R: BLAS kernel choice, hence FP32 rounding, depends on it; record it."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


def run_pytest(repo: Path, args: list[str]) -> dict:
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    return {"returncode": proc.returncode, "tail": "\n".join(proc.stdout.splitlines()[-15:])}


def volume_roundtrip(root: Path, run_id: str, payload_bytes: int = 1 << 20) -> dict:
    """Write a deterministic file, return its digest; verify a previously written one if present."""
    d = root / "_integrity"
    d.mkdir(parents=True, exist_ok=True)
    data = hashlib.sha256(run_id.encode()).digest() * (payload_bytes // 32)
    path = d / f"{run_id}.bin"
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    return {"path": str(path), "sha256": digest, "bytes": len(data)}


def volume_verify(root: Path, run_id: str, expected_sha256: str) -> dict:
    path = root / "_integrity" / f"{run_id}.bin"
    actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    return {"exists": path.exists(), "match": actual == expected_sha256, "sha256": actual}


def gpu_hardware(*, allow_bf16: bool = True) -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    p = torch.cuda.get_device_properties(0)
    smi = subprocess.run(  # noqa: S603
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    info = {
        "name": p.name,
        "memory_bytes": p.total_memory,
        "compute_capability": f"{p.major}.{p.minor}",
        "device_count": torch.cuda.device_count(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "nvidia_smi": smi,
    }
    info["is_a100_80gb"] = "A100" in p.name and p.total_memory >= A100_80GB_MIN_BYTES
    if not info["is_a100_80gb"]:
        raise RuntimeError(f"expected A100 80GB, got {info}")
    # Kernel smoke test: an available device is not proof that the locked CUDA wheels can launch kernels.
    smoke = {}
    for dtype in ((torch.float32, torch.bfloat16) if allow_bf16 else (torch.float32,)):
        x = torch.randn(256, 256, device="cuda", dtype=dtype)
        y = (x @ x).float().sum().item()
        torch.cuda.synchronize()
        smoke[str(dtype)] = bool(y == y and abs(y) != float("inf"))
    info["kernel_smoke"] = smoke
    if not all(smoke.values()):
        raise RuntimeError(f"CUDA kernel smoke test failed: {info}")
    return info


def bf16_check() -> dict:
    import torch

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    a = torch.randn(1024, 1024, device=dev, generator=g)
    b = torch.randn(1024, 1024, device=dev, generator=g)
    ref = a @ b
    out = (a.bfloat16() @ b.bfloat16()).float()
    rel = ((out - ref).norm() / ref.norm()).item()
    return {
        "is_bf16_supported": torch.cuda.is_bf16_supported(),
        "bf16_matmul_relative_error": rel,
        "ok": bool(torch.cuda.is_bf16_supported() and rel < 5e-2 and torch.isfinite(out).all().item()),
    }


def cell_check(device: str, dtype: str, width: int = 256, rank: int = 16, steps: int = 64, seed: int = 0) -> dict:
    """Forward/backward through ``steps`` recurrent steps. No optimizer, no weight update."""
    import torch

    from rina.architecture.cell import RecursiveCell

    torch.manual_seed(seed)
    cell = RecursiveCell(width, rank).to(device)
    x = torch.randn(4, steps, width, device=device)
    h = torch.zeros(4, width, device=device)
    use_amp = dtype == "bf16"
    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=use_amp):
        ys = []
        for t in range(steps):
            y, h = cell(x[:, t], h)
            ys.append(y)
        loss = torch.stack(ys).float().square().mean()
    loss.backward()
    norms = {n: p.grad.float().norm().item() for n, p in cell.named_parameters() if p.grad is not None}
    return {
        "device": device,
        "dtype": dtype,
        "loss": loss.item(),
        "params": sum(p.numel() for p in cell.parameters()),
        "all_grads_present": len(norms) == len(list(cell.parameters())),
        "all_finite": all(v == v and v != float("inf") for v in norms.values()),
        "grad_norms": norms,
    }


# ---- Linux CPU neural suite: fails on any failure, error, or skipped neural test -------------------------------
NEURAL_MODULES = (
    "test_cell",
    "test_config",
    "test_temporal",
    "test_foundation",
    "test_gpu_checks",
    "test_optimized",
    "test_opt05_dispatch",
    "test_train_step",
    "test_opt05_jobs",
)
# Tests that cannot run in the image by construction (no git history is shipped). Reported explicitly (``environment_skips``), never counted as
# passed, and still run in every checkout with history (local, CI). Any OTHER skip fails the acceptance run.
ENVIRONMENT_SKIPS = {
    "test_h1_history": "verifies signed source digests against git history at the authorization commit; the image ships files, not .git",
}
# Minimum executed tests per neural module (observed locally at registration time); guards against silent shrinkage.
MIN_EXECUTED = {
    "test_cell": 1,
    "test_config": 10,
    "test_temporal": 40,
    "test_foundation": 71,
    "test_gpu_checks": 19,
    "test_optimized": 102,
    "test_opt05_dispatch": 223,
    "test_train_step": 20,
    "test_opt05_jobs": 7,
}


def summarize_junit(xml_text: str) -> dict:
    """Count executed/skipped/failed per test module from pytest's junit XML."""
    root = ET.fromstring(xml_text)  # noqa: S314
    per: dict[str, dict[str, int]] = {}
    skipped, failed = [], []
    for case in root.iter("testcase"):
        mod = case.get("classname", "").split(".")[-1]
        d = per.setdefault(mod, {"executed": 0, "skipped": 0, "failed": 0})
        if case.find("skipped") is not None:
            d["skipped"] += 1
            skipped.append(f"{mod}::{case.get('name')}")
        elif case.find("failure") is not None or case.find("error") is not None:
            d["failed"] += 1
            bad = case.find("failure") if case.find("failure") is not None else case.find("error")
            detail = " ".join(((bad.get("message") or "") + " " + (bad.text or "")).split())[:600]
            failed.append(f"{mod}::{case.get('name')} -> {detail}")
        else:
            d["executed"] += 1
    return {"per_module": per, "skipped": skipped, "failed": failed}


def neural_problems(summary: dict, torch_version: str) -> list[str]:
    """Reasons the neural validation must be rejected (empty list = accepted)."""
    problems = []
    major, minor = (int(x) for x in torch_version.split("+")[0].split(".")[:2])
    if (major, minor) < (2, 5) or major >= 3:
        problems.append(f"torch {torch_version} is outside the declared >=2.5,<3")
    for mod in NEURAL_MODULES:
        d = summary["per_module"].get(mod)
        if d is None:
            problems.append(f"{mod}: not collected")
            continue
        if d["skipped"]:
            problems.append(f"{mod}: {d['skipped']} skipped")
        if d["executed"] < MIN_EXECUTED[mod]:
            problems.append(f"{mod}: executed {d['executed']} < required {MIN_EXECUTED[mod]}")
    if summary["failed"]:
        problems.append(f"failed/errored: {summary['failed'][:10]}")
    return problems


def remote_preflight(repo: Path, env: dict) -> dict:
    """Import required repository modules and collect the entire suite before execution; no exclusions."""
    probe_code = """
import importlib, json, os, platform, shutil, subprocess, sys
from pathlib import Path
modules = {}
for name in ('rina', 'rina.data.provenance', 'rina.training.step', 'rina.architecture.policy',
             'infra.modal.app', 'infra.modal.checks', 'infra.modal.opt05', 'scripts.f2_review', 'tests.conftest'):
    module = importlib.import_module(name)
    path = str(Path(module.__file__).resolve())
    if not path.startswith('/repo/'):
        raise RuntimeError(f'{name} imported outside verified tree: {path}')
    modules[name] = path
if platform.system() != 'Linux' or platform.machine() != 'x86_64':
    raise RuntimeError('canonical Linux x86_64 required')
if not shutil.which('openssl'):
    raise RuntimeError('openssl CLI required by transport-security tests')
subprocess.run(['openssl', 'version'], check=True, capture_output=True)
print(json.dumps({'cwd': os.getcwd(), 'sys_path': sys.path, 'modules': modules,
                  'python': sys.version, 'platform': platform.platform()}))
"""
    probe = subprocess.run(  # noqa: S603
        [sys.executable, "-c", probe_code],
        cwd=repo, env=env, capture_output=True, text=True, check=False,
    )
    if probe.returncode:
        raise RuntimeError(json.dumps({"imports_returncode": probe.returncode,
                                       "stdout": probe.stdout, "stderr": probe.stderr}, indent=2))
    collection = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "tests"],
        cwd=repo, env=env, capture_output=True, text=True, check=False,
    )
    out = {"imports_returncode": probe.returncode, "imports_stdout": probe.stdout,
           "imports_stderr": probe.stderr, "collection_returncode": collection.returncode,
           "collection_stdout": collection.stdout, "collection_stderr": collection.stderr}
    for rel in (*SOURCE_FILES, "scripts/f2_review_packet.html"):
        if not (repo / rel).is_file():
            raise RuntimeError(f"preflight missing required resource: {rel}")
    if probe.returncode or collection.returncode:
        raise RuntimeError(json.dumps({"preflight": out}, indent=2))
    return out


def neural_suite(repo: Path, expected_source_sha256: str | None = None) -> dict:
    """Run the complete suite with torch REQUIRED, reject any neural skip, then reproduce the init report."""
    import torch

    verify_source(repo, expected_source_sha256)
    preflight = remote_preflight(repo, {**os.environ, "RINA_REQUIRE_TORCH": "1"})
    xml_path = Path(tempfile.gettempdir()) / "nz-junit.xml"  # /repo may be a read-only mount
    env = {**os.environ, "RINA_REQUIRE_TORCH": "1"}
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs", f"--junitxml={xml_path}", "tests"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    summary = (
        summarize_junit(xml_path.read_text()) if xml_path.exists() else {"per_module": {}, "skipped": [], "failed": []}
    )
    problems = neural_problems(summary, torch.__version__)
    unexpected = [x for x in summary["skipped"] if x.split("::")[0] not in ENVIRONMENT_SKIPS]
    if unexpected:
        problems.append(f"acceptance requires zero skipped tests (other than the declared ENVIRONMENT_SKIPS): {unexpected}")
    src = source_digest(repo)
    if expected_source_sha256 is not None and src["sha256"] != expected_source_sha256:
        problems.append(f"source tree digest {src['sha256']} != expected {expected_source_sha256}")
    if proc.returncode != 0:
        problems.append(f"pytest returncode {proc.returncode}")
    report = subprocess.run(  # noqa: S603
        [sys.executable, "research/foundation/init_report.py"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    if report.returncode != 0:
        problems.append(f"init_report failed: {report.stderr[-500:]}")
    from rina.architecture.foundation import Foundation, FoundationConfig

    params = sum(p.numel() for p in Foundation(FoundationConfig()).parameters())
    if params != 5_575_944:
        problems.append(f"canonical parameter count {params} != 5575944")
    out = {
        "ok": not problems,
        "preflight": preflight,
        "problems": problems,
        "torch": str(torch.__version__),
        "parameters": params,
        "source_tree": src,
        "totals": {k: sum(d[k] for d in summary["per_module"].values()) for k in ("executed", "skipped", "failed")},
        "summary": summary["per_module"],
        "non_neural_skips": [x for x in summary["skipped"] if x.split("::")[0] not in NEURAL_MODULES],
        "environment_skips": {
            x: ENVIRONMENT_SKIPS[x.split("::")[0]] for x in summary["skipped"] if x.split("::")[0] in ENVIRONMENT_SKIPS
        },
        "pytest_stdout": proc.stdout,
        "pytest_stderr": proc.stderr,
        "junit_xml": xml_path.read_text() if xml_path.exists() else None,
        "pytest_tail": "\n".join(proc.stdout.splitlines()[-8:]),
        "init_report": report.stdout,
        # F4-00-R: FP32 rounding depends on the CPU and the BLAS code path; record both with the result
        "environment": {
            **env_report(),
            "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "torch_config": torch.__config__.show(),
        },
    }
    if problems:
        raise RuntimeError(json.dumps(out, indent=2))
    return out


# ---- A100 Foundation checks (registered, NOT launched without authorisation) ------------------------------------
# Thresholds below are fixed BEFORE any run. FP32 parity thresholds come from f1/CONTRACT.md; BF16 thresholds do
# not exist until a calibration run has been recorded and derived by derive_bf16_thresholds() (fixed rule).
FP32_ATOL = FP32_RTOL = 2e-4
MODEL_GRAD_REL_L2 = 1e-3
BF16_CAL_SEEDS = (0, 1, 2)
BF16_ACCEPT_SEEDS = (100, 101, 102)  # disjoint from calibration
BF16_THRESHOLD_MULTIPLIER = 2.0
BF16_THRESHOLD_FLOORS = {"route_flip_frac": 1e-3}  # every other metric: 1e-6
BF16_METRICS = (
    "logits_rel_l2",
    "logits_max_abs",
    "ce_abs_diff",
    "state_rel_l2",
    "balance_abs_diff",
    "route_flip_frac",
    "grad_rel_l2_global",
    "grad_rel_l2_max_param",
)
BF16_RULE = "threshold = max(2.0 * max over calibration seeds, floor); floor 1e-3 for route_flip_frac else 1e-6"


def _fixture(seed: int, batch: int, seq: int, vocab: int):
    """Random-token fixture (test only, never a corpus): ids, valid (right+interior padding), reset (valid only)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (batch, seq), generator=g)
    valid = torch.rand(batch, seq, generator=g) > 0.03
    valid[batch // 2 :, seq - seq // 8 :] = False
    valid[:, 0] = True
    reset = (torch.rand(batch, seq, generator=g) < 0.02) & valid
    reset[:, 0] = True
    return ids, valid, reset


def _no_tf32() -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def _close(a, b, atol: float, rtol: float) -> dict:
    d = (a - b).abs()
    return {
        "max_abs": float(d.max()),
        "max_rel": float((d / b.abs().clamp(min=1e-12)).max()),
        "ok": bool((d <= atol + rtol * b.abs()).all()),
    }


def _rel_l2(a, b) -> float:
    return float((a - b).norm() / b.norm().clamp(min=1e-30))


def operator_parity(
    device: str, batch=8, heads=4, seq=512, dim=64, chunks=(32, 64, 128), seed=0, backend="chunk"
) -> dict:
    """FP32 chunk (or chunk_wy) vs FP64 sequential oracle (and vs FP32 sequential): outputs, state, six gradients."""
    import torch
    import torch.nn.functional as F

    from rina.architecture.temporal import gated_delta

    g = torch.Generator().manual_seed(seed)
    r = lambda *sh: torch.randn(*sh, generator=g)  # noqa: E731
    base = [
        F.normalize(r(batch, heads, seq, dim), dim=-1),
        F.normalize(r(batch, heads, seq, dim), dim=-1),
        r(batch, heads, seq, dim),
        torch.rand(batch, heads, seq, generator=g) * 0.2 + 0.8,
        torch.rand(batch, heads, seq, generator=g),
        r(batch, heads, dim, dim),
    ]
    _, valid, reset = _fixture(seed + 1, batch, seq, 2)
    cot_y, cot_s = r(batch, heads, seq, dim), r(batch, heads, dim, dim)
    valid_m = valid[:, None, :, None].to(device)
    out: dict = {}

    def run(dtype, backend, chunk):
        ins = [x.to(device=device, dtype=dtype).requires_grad_() for x in base]
        y, s = gated_delta(*ins, reset.to(device), valid.to(device), backend=backend, chunk_size=chunk)
        gr = torch.autograd.grad(
            (y, s), ins, (cot_y.to(device=device, dtype=dtype) * valid_m, cot_s.to(device=device, dtype=dtype))
        )
        return y.detach() * valid_m, s.detach(), [x.detach() for x in gr]

    oracle = run(torch.float64, "reference", 64)
    refs = {"fp64_oracle": oracle, "fp32_sequential": run(torch.float32, "reference", 64)}
    for chunk in chunks:
        y, s, gr = run(torch.float32, backend, chunk)
        for name, (oy, os_, og) in refs.items():
            if name == "fp32_sequential" and chunk != chunks[0]:
                continue
            ref_cast = lambda x: x.to(torch.float32)  # noqa: E731
            res = {
                "y": _close(y, ref_cast(oy), FP32_ATOL, FP32_RTOL),
                "state": _close(s, ref_cast(os_), FP32_ATOL, FP32_RTOL),
            }
            for label, a, b in zip(("q", "k", "v", "alpha", "beta", "state0"), gr, og, strict=True):
                res[f"grad_{label}"] = _close(a, ref_cast(b), FP32_ATOL, FP32_RTOL)
            out[f"chunk{chunk}_vs_{name}"] = res
    out["ok"] = all(v["ok"] for case in out.values() for v in case.values())
    return out


def _models(device: str, cfg, seed: int, ref_overrides=None):
    import dataclasses

    import torch

    from rina.architecture.foundation import Foundation

    torch.manual_seed(seed)
    chunk = Foundation(cfg).to(device)
    ref = Foundation(dataclasses.replace(cfg, **(ref_overrides or {"temporal_backend": "reference"}))).to(device)
    ref.load_state_dict(chunk.state_dict())
    return chunk, ref


def _route_capture(model):
    store: list = []
    handle = model.router.register_forward_hook(lambda mod, i, o, s=store: s.append(o.detach().argmax(-1)))
    return store, handle


def model_parity(device: str, cfg=None, batch=8, seq=512, seed=0, ref_overrides=None, loss_impl="reference") -> dict:
    """Full model, FP32: candidate `cfg` vs oracle backends (logits, state, balance, load, gradients, route flips).

    Default: chunk vs sequential temporal backend. With ref_overrides={"temporal_backend": "reference",
    "expert_backend": "loop"} it compares an optimized configuration against the complete oracle."""

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import foundation_loss

    cfg = cfg or FoundationConfig()
    chunk, ref = _models(device, cfg, seed, ref_overrides)
    ids, valid, reset = (x.to(device) for x in _fixture(seed, batch, seq, cfg.vocab))
    res, routes, grads = [], [], []
    for m, impl in ((chunk, loss_impl), (ref, "reference")):
        routes.append(_route_capture(m)[0])
        logits, state, bal, load = m(ids, reset=reset, valid=valid)
        total, _ = foundation_loss(logits, bal, ids, valid, reset, impl=impl)
        total.backward()
        m.release_unrouted_expert_grads(load)
        res.append((logits.detach()[valid], state.detach(), bal.detach(), load))
        grads.append({n: p.grad.detach() for n, p in m.named_parameters() if p.grad is not None})
    out = {
        "logits": _close(res[0][0], res[1][0], FP32_ATOL, FP32_RTOL),
        "state": _close(res[0][1], res[1][1], FP32_ATOL, FP32_RTOL),
        "balance": _close(res[0][2], res[1][2], FP32_ATOL, FP32_RTOL),
    }
    flat = valid.reshape(-1)
    flips = [int((a[flat] != b[flat]).sum()) for a, b in zip(routes[0], routes[1], strict=True)]
    out["route_flips_per_loop"] = flips  # reported, not failed (near-tie flips)
    only = sorted(set(grads[0]) ^ set(grads[1]))
    out["grad_param_sets"] = {"ok": not only, "mismatched": only}
    worst = max(
        (_rel_l2(grads[0][n], grads[1][n]), n) for n in grads[0] if n in grads[1] and float(grads[1][n].norm()) > 0
    )
    out["grad_rel_l2_worst"] = {"value": worst[0], "param": worst[1], "ok": worst[0] <= MODEL_GRAD_REL_L2}
    out["ok"] = all(v["ok"] for k, v in out.items() if isinstance(v, dict))
    return out


def invariants(device: str, cfg=None, seed=0) -> dict:
    """Causality, streaming parity and padding invariance of the chunk model on the target device."""
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import Foundation

    cfg = cfg or FoundationConfig()
    torch.manual_seed(seed)
    m = Foundation(cfg).to(device).eval()
    ids, valid, reset = (x.to(device) for x in _fixture(seed, 2, 96, cfg.vocab))
    full = torch.ones_like(valid)
    with torch.no_grad():
        y = m(ids, reset=reset)[0]
        alt = ids.clone()
        alt[:, 50:] = (alt[:, 50:] + 7) % cfg.vocab
        causal = float((m(alt, reset=reset)[0][:, :50] - y[:, :50]).abs().max())
        st, ys = None, []
        for lo, hi in ((0, 5), (5, 6), (6, 40), (40, 96)):
            yy, st, _, _ = m(ids[:, lo:hi], st, reset[:, lo:hi])
            ys.append(yy)
        stream = float((torch.cat(ys, 1) - y).abs().max())
        keep = torch.arange(0, 96, 2, device=device)  # interior padding: drop every other token
        ya, sa, _, _ = m(ids[:, keep], reset=reset[:, keep])
        padded_valid = torch.zeros_like(full)
        padded_valid[:, keep] = True
        pad_ids = ids.clone()
        pad_ids[:, 1::2] = 0
        yb, sb, _, _ = m(pad_ids, reset=torch.zeros_like(reset) | (reset & padded_valid), valid=padded_valid)
        pad = max(float((yb[:, keep] - ya).abs().max()), float((sb - sa).abs().max()))
    res = {"causal_max": causal, "streaming_max": stream, "padding_max": pad}
    res["ok"] = max(res.values()) <= FP32_ATOL
    return res


def foundation_parity(device: str = "cuda", **small) -> dict:
    """FP32 acceptance on real shapes; TF32 off. Raises if any acceptance threshold is violated."""
    if device == "cuda":
        _no_tf32()
    out = {
        "operator": operator_parity(device, **small.get("operator", {})),
        "model": model_parity(device, **small.get("model", {})),
        "invariants": invariants(device, **small.get("inv", {})),
    }
    out["ok"] = all(v["ok"] for v in out.values())
    if not out["ok"]:
        raise RuntimeError(json.dumps(out, indent=2))
    return out


def bf16_metrics(device: str, seed: int, cfg=None, batch=8, seq=512) -> dict:
    """BF16-autocast vs FP32 on identical weights/inputs. Pure measurement: returns numbers, applies no threshold."""
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import Foundation, foundation_loss

    cfg = cfg or FoundationConfig()
    if device == "cuda":
        _no_tf32()
    torch.manual_seed(seed)
    m = Foundation(cfg).to(device)
    ids, valid, reset = (x.to(device) for x in _fixture(seed, batch, seq, cfg.vocab))
    runs = []
    for mode in ("fp32", "bf16"):
        m.zero_grad()
        routes, hook = _route_capture(m)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=mode == "bf16"):
            logits, state, bal, _ = m(ids, reset=reset, valid=valid)
        total, ce = foundation_loss(logits.float(), bal, ids, valid, reset)
        total.backward()
        grads = {n: p.grad.detach().float().clone() for n, p in m.named_parameters() if p.grad is not None}
        runs.append(
            (logits.detach().float()[valid], state.detach(), bal.detach().float(), ce.detach().float(), routes, grads)
        )
        hook.remove()
    (l32, s32, b32, c32, r32, g32), (l16, s16, b16, c16, r16, g16) = runs
    flat = valid.reshape(-1)
    flips = sum(int((a[flat] != b[flat]).sum()) for a, b in zip(r32, r16, strict=True))
    per_param = [_rel_l2(g16[n], g32[n]) for n in g32 if float(g32[n].norm()) > 0]
    cat = lambda g: torch.cat([g[n].flatten() for n in sorted(g)])  # noqa: E731
    finite = all(torch.isfinite(x).all() for x in (l16, s16, b16, c16, cat(g16)))
    if not finite:
        raise RuntimeError("non-finite BF16 outputs or gradients")
    return {
        "logits_rel_l2": _rel_l2(l16, l32),
        "logits_max_abs": float((l16 - l32).abs().max()),
        "ce_abs_diff": float((c16 - c32).abs()),
        "state_rel_l2": _rel_l2(s16, s32),
        "balance_abs_diff": float((b16 - b32).abs()),
        "route_flip_frac": flips / (len(r32) * int(flat.sum())),
        "grad_rel_l2_global": _rel_l2(cat(g16), cat(g32)),
        "grad_rel_l2_max_param": max(per_param),
    }


def bf16_calibration(device: str = "cuda", **small) -> dict:
    """CALIBRATION ONLY: records the BF16 error envelope on seeds BF16_CAL_SEEDS. Has no pass/fail threshold."""
    runs = {str(s): bf16_metrics(device, s, **small) for s in BF16_CAL_SEEDS}
    return {"seeds": list(BF16_CAL_SEEDS), "runs": runs, "rule": BF16_RULE, "thresholds": derive_bf16_thresholds(runs)}


def derive_bf16_thresholds(runs: dict) -> dict:
    """The only way thresholds are produced: fixed multiplier over the calibration maximum, with fixed floors."""
    return {
        m: max(BF16_THRESHOLD_MULTIPLIER * max(r[m] for r in runs.values()), BF16_THRESHOLD_FLOORS.get(m, 1e-6))
        for m in BF16_METRICS
    }


def validate_threshold_file(spec: dict) -> dict:
    """Reject thresholds that are not exactly the pre-registered function of recorded calibration runs."""
    if spec.get("rule") != BF16_RULE or tuple(spec.get("seeds", ())) != BF16_CAL_SEEDS:
        raise ValueError("threshold file does not follow the pre-registered rule/seeds")
    expected = derive_bf16_thresholds(spec["runs"])
    got = spec["thresholds"]
    if set(got) != set(expected) or any(
        abs(got[k] - expected[k]) > 1e-12 * max(1.0, abs(expected[k])) for k in expected
    ):
        raise ValueError("thresholds do not equal derive_bf16_thresholds(calibration runs)")
    return got


def bf16_acceptance(thresholds_path: Path, device: str = "cuda", **small) -> dict:
    """ACCEPTANCE: fresh seeds, thresholds only from a validated calibration record. Raises on any violation."""
    thresholds = validate_threshold_file(json.loads(Path(thresholds_path).read_text()))
    runs = {str(s): bf16_metrics(device, s, **small) for s in BF16_ACCEPT_SEEDS}
    bad = {s: {m: v for m, v in r.items() if v > thresholds[m]} for s, r in runs.items()}
    out = {
        "seeds": list(BF16_ACCEPT_SEEDS),
        "runs": runs,
        "thresholds": thresholds,
        "violations": {s: b for s, b in bad.items() if b},
    }
    out["ok"] = not out["violations"]
    if not out["ok"]:
        raise RuntimeError(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------------------------------
# FP32 profiling (measurement only). The forward/backward profile NEVER constructs an optimizer; the
# optimizer step lives in its own function and its own job so that it needs its own authorization.
# --------------------------------------------------------------------------------------------------
PROFILE_SHAPES = ((8, 512), (16, 512), (8, 1024))  # (batch, seq); (8, 512) is the validated acceptance shape
PROFILE_OP_SHAPE = (8, 512)


class _Timer:
    """CUDA-event timer on GPU (async-correct), perf_counter on CPU (logic tests only)."""

    def __init__(self, device: str):
        import torch

        self.torch, self.cuda = torch, device == "cuda"

    def mark(self):
        if self.cuda:
            e = self.torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        import time

        return time.perf_counter()

    def ms(self, a, b) -> float:
        if self.cuda:
            b.synchronize()
            return float(a.elapsed_time(b))
        return (b - a) * 1000.0


def _stats(xs: list[float]) -> dict:
    xs = sorted(xs)
    return {"median": xs[len(xs) // 2], "min": xs[0], "max": xs[-1], "n": len(xs)}


def _profile_one(device, cfg, batch, seq, warmup, iters, seed):
    import torch

    from rina.architecture.foundation import Foundation, foundation_loss

    t = _Timer(device)
    torch.manual_seed(seed)
    m = Foundation(cfg).to(device)
    ids, valid, reset = (x.to(device) for x in _fixture(seed, batch, seq, cfg.vocab))
    cuda = device == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    param_bytes = sum(p.numel() * p.element_size() for p in m.parameters())
    fwd, bwd, inf = [], [], []
    peak_fwd = peak_bwd = None
    for i in range(warmup + iters):
        m.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        a = t.mark()
        logits, _, bal, _ = m(ids, reset=reset, valid=valid)
        total, _ = foundation_loss(logits, bal, ids, valid, reset)
        b = t.mark()
        if cuda and i == warmup:
            peak_fwd = torch.cuda.max_memory_allocated()
        total.backward()
        c = t.mark()
        if i >= warmup:
            fwd.append(t.ms(a, b))
            bwd.append(t.ms(b, c))
            if cuda and peak_bwd is None:
                peak_bwd = torch.cuda.max_memory_allocated()
    with torch.no_grad():
        for i in range(warmup + iters):
            a = t.mark()
            m(ids, reset=reset, valid=valid)
            b = t.mark()
            if i >= warmup:
                inf.append(t.ms(a, b))
    step = [f + g for f, g in zip(fwd, bwd, strict=True)]
    med = _stats(step)["median"]
    return {
        "batch": batch,
        "seq": seq,
        "tokens_per_step": batch * seq,
        "forward_ms": _stats(fwd),
        "backward_ms": _stats(bwd),
        "forward_backward_ms": _stats(step),
        "inference_forward_ms": _stats(inf),
        "train_tokens_per_s_median": batch * seq / (med / 1000.0),
        "inference_tokens_per_s_median": batch * seq / (_stats(inf)["median"] / 1000.0),
        "param_bytes": param_bytes,
        "peak_alloc_bytes_after_forward": peak_fwd,
        "peak_alloc_bytes_forward_backward": peak_bwd,
    }


def _operator_table(device, cfg, batch, seq, seed, top):
    """Self device time per operator over fwd+bwd of 3 steps; also the device-busy fraction (launch-bound test)."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    from rina.architecture.foundation import Foundation, foundation_loss

    torch.manual_seed(seed)
    m = Foundation(cfg).to(device)
    ids, valid, reset = (x.to(device) for x in _fixture(seed, batch, seq, cfg.vocab))

    def step():
        m.zero_grad(set_to_none=True)
        logits, _, bal, _ = m(ids, reset=reset, valid=valid)
        foundation_loss(logits, bal, ids, valid, reset)[0].backward()

    for _ in range(2):
        step()
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device == "cuda" else [])
    t = _Timer(device)
    with profile(activities=acts) as prof:
        a = t.mark()
        for _ in range(3):
            step()
        b = t.mark()
        if device == "cuda":
            torch.cuda.synchronize()
    wall_ms = t.ms(a, b)
    key = (
        "self_device_time_total"
        if hasattr(prof.key_averages()[0], "self_device_time_total")
        else "self_cuda_time_total"
    )
    ev = [e for e in prof.key_averages() if getattr(e, key) > 0 or device == "cpu"]
    ev.sort(key=lambda e: -(getattr(e, key) if device == "cuda" else e.self_cpu_time_total))
    total_dev = sum(getattr(e, key) for e in prof.key_averages()) if device == "cuda" else None
    rows = [
        {
            "op": e.key,
            "count": e.count,
            "self_device_us": getattr(e, key),
            "self_cpu_us": e.self_cpu_time_total,
            "device_pct": (100.0 * getattr(e, key) / total_dev) if total_dev else None,
        }
        for e in ev[:top]
    ]
    return {
        "batch": batch,
        "seq": seq,
        "steps_profiled": 3,
        "wall_ms": wall_ms,
        "device_busy_fraction": (total_dev / 1000.0 / wall_ms) if total_dev else None,
        "top_ops": rows,
    }


def fp32_profile(device="cuda", cfg=None, shapes=PROFILE_SHAPES, warmup=3, iters=10, seed=0, top=20) -> dict:
    """Throughput, memory, forward/backward latency and operator bottlenecks, FP32 (TF32 off). NO optimizer."""
    import dataclasses

    import torch

    from rina.architecture.config import FoundationConfig

    cfg = cfg or FoundationConfig()
    if device == "cuda":
        _no_tf32()
    out = {
        "precision": "fp32 (TF32 off)",
        "optimizer": None,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "config": cfg.to_dict(),
        "shapes": [_profile_one(device, cfg, b, s, warmup, iters, seed) for b, s in shapes],
        "operators": _operator_table(device, cfg, *PROFILE_OP_SHAPE if device == "cuda" else shapes[0], seed, top),
    }
    ref_cfg = dataclasses.replace(cfg, temporal_backend="reference")
    b, s = PROFILE_OP_SHAPE if device == "cuda" else shapes[0]
    out["reference_backend_comparison"] = _profile_one(device, ref_cfg, b, s, 1, 3, seed)
    out["chunk_vs_reference_speedup"] = (
        out["reference_backend_comparison"]["forward_backward_ms"]["median"]
        / next(r for r in out["shapes"] if (r["batch"], r["seq"]) == (b, s))["forward_backward_ms"]["median"]
        if any((r["batch"], r["seq"]) == (b, s) for r in out["shapes"])
        else None
    )
    return out


def fp32_optimizer_step_profile(device="cuda", cfg=None, batch=8, seq=512, warmup=3, iters=10, seed=0) -> dict:
    """SEPARATE, separately-authorized job body. Times AdamW steps on a THROWAWAY random-init model with random-token
    test tensors: no data, no checkpoint is written, nothing is trained or kept. Measures step latency and the extra
    memory held by optimizer state; says nothing about learning."""
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import Foundation, foundation_loss

    cfg = cfg or FoundationConfig()
    if device == "cuda":
        _no_tf32()
    t = _Timer(device)
    torch.manual_seed(seed)
    m = Foundation(cfg).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.0)
    ids, valid, reset = (x.to(device) for x in _fixture(seed, batch, seq, cfg.vocab))
    step_ms, full_ms = [], []
    peak = None
    for i in range(warmup + iters):
        opt.zero_grad(set_to_none=True)
        a = t.mark()
        logits, _, bal, _ = m(ids, reset=reset, valid=valid)
        foundation_loss(logits, bal, ids, valid, reset)[0].backward()
        b = t.mark()
        opt.step()
        c = t.mark()
        if i >= warmup:
            step_ms.append(t.ms(b, c))
            full_ms.append(t.ms(a, c))
    if device == "cuda":
        peak = torch.cuda.max_memory_allocated()
    finite = all(bool(torch.isfinite(p).all()) for p in m.parameters())
    if not finite:
        raise RuntimeError("non-finite parameters after optimizer steps")
    state_bytes = sum(
        v.numel() * v.element_size() for s in opt.state.values() for v in s.values() if torch.is_tensor(v)
    )
    return {
        "optimizer": "AdamW(lr=1e-4, weight_decay=0) on a throwaway random-init model; nothing saved",
        "batch": batch,
        "seq": seq,
        "optimizer_step_ms": _stats(step_ms),
        "forward_backward_plus_step_ms": _stats(full_ms),
        "optimizer_state_bytes": state_bytes,
        "peak_alloc_bytes": peak,
        "finite": finite,
    }


# --------------------------------------------------------------------------------------------------
# Optimization milestone (OPT-01..04). Measurement and parity only: no optimizer, no data, no training.
# --------------------------------------------------------------------------------------------------
OPTIMIZED_BACKENDS = {"expert_backend": "grouped", "temporal_backend": "chunk_wy"}
ORACLE_BACKENDS = {"expert_backend": "loop", "temporal_backend": "reference"}
SWEEP_BATCHES = (8, 16, 32, 64, 128, 256)
SWEEP_CHUNKS = (32, 64, 128)
SWEEP_SEQ = 512
SWEEP_MEMORY_BUDGET_BYTES = 60 * 2**30  # of 80 GB; leaves headroom for allocator fragmentation
SWEEP_TIME_BUDGET_S = 420.0  # remaining configurations are recorded as skipped, never silently dropped
# variant -> (config overrides, loss impl). "baseline" = the configuration measured in gpu_fp32_profile.json.
SWEEP_VARIANTS = {"baseline": ({}, "reference"), "optimized": (OPTIMIZED_BACKENDS, "ignore_index")}
SWEEP_ABLATIONS = {
    "grouped_only": ({"expert_backend": "grouped"}, "reference"),
    "chunk_wy_only": ({"temporal_backend": "chunk_wy"}, "reference"),
    "loss_only": ({}, "ignore_index"),
}
# aten ops that read a device value on the host (or need it to size an output) => CUDA synchronisation points
HOST_SYNC_OPS = frozenset(
    {
        "aten.nonzero",
        "aten._local_scalar_dense",
        "aten.item",
        "aten.bincount",
        "aten.unique",
        "aten._unique2",
        "aten.masked_select",
        "aten.one_hot",
        "aten.repeat_interleave",
        "aten.is_nonzero",
    }
)


def predicted_peak_bytes(prev_batch: int, prev_peak: int, batch: int) -> int:
    """Linear-in-batch extrapolation of peak memory. Conservative: the fixed (parameter) part is scaled too."""
    return int(prev_peak * batch / prev_batch)


# A configuration with no measured row of its own variant is predicted from another variant's row times this factor.
CROSS_VARIANT_MEMORY_FACTOR = 2.0


def memory_guard(rows: list, variant: str, batch: int, chunk: int, min_batch: int, budget: int) -> dict:
    """Decide BEFORE running (variant, batch, chunk) whether its predicted peak fits the budget. Applies to every
    phase of the sweep (batch ascent, chunk sweep, ablations). Basis: the measured all-phase peak of the closest row
    at a batch <= this one (same variant preferred; else any variant x CROSS_VARIANT_MEMORY_FACTOR), scaled linearly
    in batch and by max(1, chunk / basis chunk) (the WY chunk terms grow linearly with the chunk). With no basis the
    configuration may run only at the smallest sweep batch. Rows without a recorded peak (CPU) give no basis."""
    measured = [r for r in rows if r.get("peak_alloc_bytes_all_phases") and r["batch"] <= batch]
    same = [r for r in measured if r["variant"] == variant]
    pool = same or measured
    if not pool:
        if batch <= min_batch or not rows or not any(r.get("peak_alloc_bytes_all_phases") for r in rows):
            return {"ok": True, "predicted_bytes": None, "basis": None}
        return {"ok": False, "predicted_bytes": None, "basis": None, "reason": "no measured basis for memory"}
    basis = max(pool, key=lambda r: (r["batch"], r["chunk_size"] == chunk, -abs(r["chunk_size"] - chunk)))
    scale = max(1.0, chunk / basis["chunk_size"]) * (1.0 if same else CROSS_VARIANT_MEMORY_FACTOR)
    pred = int(predicted_peak_bytes(basis["batch"], basis["peak_alloc_bytes_all_phases"], batch) * scale)
    out = {
        "ok": pred <= budget,
        "predicted_bytes": pred,
        "basis": (basis["variant"], basis["batch"], basis["chunk_size"]),
    }
    if not out["ok"]:
        out["reason"] = f"predicted peak {pred} B > budget {budget} B"
    return out


def aten_op_counts(step) -> dict:
    """Run `step()` once under a dispatch-mode logger: aten ops dispatched (a device-independent proxy for kernel
    launches) and how many of them are host-synchronising. Counts, not time."""
    from torch.utils._python_dispatch import TorchDispatchMode

    ops: list[str] = []

    class _Log(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            ops.append(str(func.overloadpacket))
            return func(*args, **(kwargs or {}))

    with _Log():
        step()
    syncs = [o for o in ops if o in HOST_SYNC_OPS]
    by_op = {o: syncs.count(o) for o in set(syncs)}
    return {"aten_ops": len(ops), "host_sync_ops": len(syncs), "host_sync_by_op": by_op}


def _cuda_sync_events(step) -> int:
    """Synchronisations CUDA itself reports for one step (torch.cuda.set_sync_debug_mode warnings)."""
    import warnings

    import torch

    torch.cuda.synchronize()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            step()
        finally:
            torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    return sum("synchroniz" in str(w.message).lower() for w in caught)


def device_interval_stats(events) -> dict:
    """Device activity from profiler device events (duck-typed: `.name`, `.time_range.start/.end` in us).

    Busy time is the length of the UNION of the event intervals, so overlapping events (concurrent streams,
    a memcpy under a kernel, duplicate records) are never counted twice; `overlap_us` = sum - union exposes any.
    `span_us` runs from the first device start to the last device end."""
    iv = sorted((float(e.time_range.start), float(e.time_range.end)) for e in events)
    union = 0.0
    cur_s = cur_e = None
    for s, e in iv:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                union += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        union += cur_e - cur_s
    total = sum(e - s for s, e in iv)
    names = [str(e.name) for e in events]
    copies = sum(n.startswith(("Memcpy", "Memset")) or "memcpy" in n.lower() or "memset" in n.lower() for n in names)
    return {
        "device_events": len(iv),
        "kernels": len(iv) - copies,
        "memcpy_memset": copies,
        "busy_union_us": union,
        "busy_sum_us": total,
        "overlap_us": total - union,
        "span_us": (max(e for _, e in iv) - iv[0][0]) if iv else 0.0,  # last END, not the last start
    }


LAUNCH_APIS = ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernelEx")
SYNC_APIS = ("cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize")


def _launch_profile(device: str, step) -> dict:
    """One profiled training step: kernels launched, runtime launch and synchronisation calls, device busy time as
    the union of device intervals (no double counting) vs wall time and vs the device's own active span."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    if device != "cuda":
        return {"device_events": None, "device_busy_ms": None, "wall_ms": None, "device_busy_fraction": None}
    t = _Timer(device)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        a = t.mark()
        step()
        b = t.mark()
        torch.cuda.synchronize()  # the harness's own sync: exactly one cudaDeviceSynchronize, subtracted below
    wall = t.ms(a, b)
    events = list(prof.events())
    device_events = [e for e in events if str(getattr(e, "device_type", "")).endswith("CUDA")]
    dev = device_interval_stats(device_events)
    host = [str(e.name) for e in events if not str(getattr(e, "device_type", "")).endswith("CUDA")]
    sync_calls = {k: host.count(k) for k in SYNC_APIS}
    sync_calls["cudaDeviceSynchronize"] = max(0, sync_calls["cudaDeviceSynchronize"] - 1)
    launch_cpu_us = sum(e.self_cpu_time_total for e in prof.key_averages() if "LaunchKernel" in e.key)
    return {
        **dev,
        "device_busy_ms": dev["busy_union_us"] / 1000.0,
        "wall_ms": wall,
        "device_busy_fraction": dev["busy_union_us"] / 1000.0 / wall if wall else None,
        "device_span_utilization": dev["busy_union_us"] / dev["span_us"] if dev["span_us"] else None,
        "kernel_launch_api_calls": sum(host.count(k) for k in LAUNCH_APIS),
        "sync_api_calls_in_step": sync_calls,
        "launch_api_cpu_ms": launch_cpu_us / 1000.0,
    }


def sweep_one(device, cfg, loss_impl, batch, seq, warmup=3, iters=10, seed=0) -> dict:
    """One configuration. Cold first step (allocator / cuBLAS initialisation; no compilation is used anywhere) is
    reported separately from the warm medians. Supervised tokens = target_mask count (padding/resets excluded).
    `peak_alloc_bytes_all_phases` is the peak over EVERY phase of this row (timing, inference, op count, sync count,
    profiler); the memory guard and the cap check use it."""
    import torch

    from rina.architecture.foundation import Foundation, foundation_loss, target_mask

    t = _Timer(device)
    torch.manual_seed(seed)
    cuda = device == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    m = Foundation(cfg).to(device)
    ids, valid, reset = (x.to(device) for x in _fixture(seed, batch, seq, cfg.vocab))
    supervised = int(target_mask(ids, valid, reset).sum())

    def step():
        m.zero_grad(set_to_none=True)
        logits, _, bal, _ = m(ids, reset=reset, valid=valid)
        foundation_loss(logits, bal, ids, valid, reset, impl=loss_impl)[0].backward()

    a = t.mark()
    step()
    cold = t.ms(a, t.mark())
    fwd, bwd, inf = [], [], []
    for i in range(warmup + iters):
        m.zero_grad(set_to_none=True)
        a = t.mark()
        logits, _, bal, _ = m(ids, reset=reset, valid=valid)
        total, _ = foundation_loss(logits, bal, ids, valid, reset, impl=loss_impl)
        b = t.mark()
        total.backward()
        c = t.mark()
        if i >= warmup:
            fwd.append(t.ms(a, b))
            bwd.append(t.ms(b, c))
    del logits, total
    peak_train = torch.cuda.max_memory_allocated() if cuda else None
    with torch.no_grad():
        for i in range(warmup + iters):
            a = t.mark()
            m(ids, reset=reset, valid=valid)
            b = t.mark()
            if i >= warmup:
                inf.append(t.ms(a, b))
    step_ms = _stats([f + g for f, g in zip(fwd, bwd, strict=True)])
    ops = aten_op_counts(step)
    sync_events = _cuda_sync_events(step) if cuda else None
    launch = _launch_profile(device, step)
    out = {
        "batch": batch,
        "seq": seq,
        "chunk_size": cfg.chunk_size,
        "expert_backend": cfg.expert_backend,
        "temporal_backend": cfg.temporal_backend,
        "loss_impl": loss_impl,
        "tokens_per_step": batch * seq,
        "supervised_tokens_per_step": supervised,
        "cold_first_step_ms": cold,
        "forward_ms": _stats(fwd),
        "backward_ms": _stats(bwd),
        "forward_backward_ms": step_ms,
        "inference_forward_ms": _stats(inf),
        "train_tokens_per_s_median": batch * seq / (step_ms["median"] / 1000.0),
        "supervised_tokens_per_s_median": supervised / (step_ms["median"] / 1000.0),
        "inference_tokens_per_s_median": batch * seq / (_stats(inf)["median"] / 1000.0),
        "peak_alloc_bytes_forward_backward": peak_train,
        "peak_alloc_bytes_all_phases": torch.cuda.max_memory_allocated() if cuda else None,
        "ops_per_train_step": ops,
        "cuda_sync_events_per_train_step": sync_events,
        "launch_profile": launch,
    }
    return out


def fp32_sweep(
    device="cuda",
    cfg=None,
    batches=SWEEP_BATCHES,
    chunks=SWEEP_CHUNKS,
    seq=SWEEP_SEQ,
    warmup=3,
    iters=10,
    seed=0,
    memory_budget_bytes=SWEEP_MEMORY_BUDGET_BYTES,
    time_budget_s=SWEEP_TIME_BUDGET_S,
) -> dict:
    """OPT-01 controlled sweep, FP32 (TF32 off), NO optimizer. Not every combination is run. Order (baseline and
    optimized comparisons first, ablations last, so the time budget cuts optional work first):
    A) batch sweep at the configured chunk for baseline and optimized, ascending; ascent stops at the first batch
       refused by the memory guard or hitting OOM;
    B) chunk sweep for both variants at batch 16 (the recorded baseline shape) and at each variant's best batch;
    C) single-backend ablations at batch 16, then at the optimized best batch.
    Memory is enforced in EVERY phase twice: `memory_guard` refuses any configuration whose predicted peak exceeds
    the budget, and on CUDA the caching allocator is capped at the budget (set_per_process_memory_fraction), so an
    unpredicted excess raises OOM (recorded as skipped) instead of using more; each row's all-phase peak is
    checked against the budget. Anything not run (memory, OOM, time budget) is listed under `skipped` with the
    reason."""
    import dataclasses
    import time

    import torch

    from rina.architecture.config import FoundationConfig

    cfg = cfg or FoundationConfig()
    cuda = device == "cuda"
    cap = None
    if cuda:
        _no_tf32()
        total_mem = torch.cuda.get_device_properties(0).total_memory
        cap = min(1.0, memory_budget_bytes / total_mem)
        torch.cuda.set_per_process_memory_fraction(cap)
    oom_types = (torch.cuda.OutOfMemoryError,) if cuda else (MemoryError,)
    t0 = time.monotonic()
    rows, skipped = [], []
    done: dict = {}
    min_batch = min(batches)

    def measure(variant, overrides, impl, batch, chunk):
        key = (variant, batch, chunk)
        if key in done:
            return done[key]
        if time.monotonic() - t0 > time_budget_s:
            skipped.append({"variant": variant, "batch": batch, "chunk": chunk, "reason": "time budget"})
            done[key] = None
            return None
        guard = memory_guard(rows, variant, batch, chunk, min_batch, memory_budget_bytes)
        if not guard["ok"]:
            skipped.append({"variant": variant, "batch": batch, "chunk": chunk, "reason": guard["reason"]})
            done[key] = "memory"
            return "memory"
        c = dataclasses.replace(cfg, **overrides, chunk_size=chunk)
        try:
            r = sweep_one(device, c, impl, batch, seq, warmup, iters, seed)
        except oom_types as exc:
            if cuda:
                torch.cuda.empty_cache()
            skipped.append({"variant": variant, "batch": batch, "chunk": chunk, "reason": f"OOM: {exc}"[:300]})
            done[key] = "oom"
            return "oom"
        finally:
            if cuda:
                torch.cuda.empty_cache()
        peak = r["peak_alloc_bytes_all_phases"]
        if peak is not None and peak > memory_budget_bytes:  # cannot happen under the allocator cap; checked anyway
            raise RuntimeError(f"{key}: all-phase peak {peak} B exceeded the memory budget {memory_budget_bytes} B")
        r["variant"] = variant
        r["memory_prediction"] = guard
        rows.append(r)
        done[key] = r
        return r

    try:
        best = {}
        for variant, (overrides, impl) in SWEEP_VARIANTS.items():
            for batch in sorted(batches):
                r = measure(variant, overrides, impl, batch, cfg.chunk_size)
                if r in ("oom", "memory"):
                    break
            runs = [r for r in rows if r["variant"] == variant]
            if runs:
                best[variant] = max(runs, key=lambda r: r["supervised_tokens_per_s_median"])["batch"]
        for variant, (overrides, impl) in SWEEP_VARIANTS.items():
            for batch in sorted({b for b in (16, best.get(variant)) if b in batches}):
                for chunk in chunks:
                    measure(variant, overrides, impl, batch, chunk)
        for batch in sorted({b for b in (16, best.get("optimized")) if b in batches}):
            for variant, (overrides, impl) in SWEEP_ABLATIONS.items():
                measure(variant, overrides, impl, batch, cfg.chunk_size)
    finally:
        if cuda:
            torch.cuda.set_per_process_memory_fraction(1.0)
    return {
        "precision": "fp32 (TF32 off)",
        "optimizer": None,
        "compilation": "none (eager PyTorch only; cold_first_step_ms isolates first-step initialisation)",
        "device": torch.cuda.get_device_name() if cuda else "cpu",
        "config": cfg.to_dict(),
        "variants": {
            k: {"overrides": o, "loss_impl": i} for k, (o, i) in {**SWEEP_VARIANTS, **SWEEP_ABLATIONS}.items()
        },
        "memory_budget_bytes": memory_budget_bytes,
        "allocator_memory_fraction_cap": cap,
        "time_budget_s": time_budget_s,
        "elapsed_s": time.monotonic() - t0,
        "rows": rows,
        "skipped": skipped,
        "summary": sweep_summary(rows, cfg.chunk_size),
        "exploratory_target_supervised_tokens_per_s": 700_000,  # NOT an acceptance threshold
    }


def sweep_summary(rows: list, default_chunk: int) -> dict:
    """Speedups only at IDENTICAL (batch, chunk) shapes, plus each variant's best measured configuration."""
    by = {(r["variant"], r["batch"], r["chunk_size"]): r for r in rows}
    speedups = {}
    for (variant, batch, chunk), r in sorted(by.items()):
        base = by.get(("baseline", batch, chunk))
        if variant != "baseline" and base:
            speedups[f"{variant}@b{batch}c{chunk}"] = {
                "forward_backward": base["forward_backward_ms"]["median"] / r["forward_backward_ms"]["median"],
                "forward": base["forward_ms"]["median"] / r["forward_ms"]["median"],
                "backward": base["backward_ms"]["median"] / r["backward_ms"]["median"],
                "inference": base["inference_forward_ms"]["median"] / r["inference_forward_ms"]["median"],
            }
    out = {"speedup_vs_baseline_same_shape": speedups}
    key16 = f"optimized@b16c{default_chunk}"
    if key16 in speedups:
        out[f"speedup_at_batch16_chunk{default_chunk}"] = speedups[key16]["forward_backward"]
    for variant in sorted({r["variant"] for r in rows}):
        runs = [r for r in rows if r["variant"] == variant]
        top = max(runs, key=lambda r: r["supervised_tokens_per_s_median"])
        out[f"best_{variant}"] = {
            k: top[k]
            for k in (
                "batch",
                "chunk_size",
                "supervised_tokens_per_s_median",
                "train_tokens_per_s_median",
                "peak_alloc_bytes_all_phases",
            )
        }
    return out


def dispatch_sync_free(device: str, n_tokens=8192, seed=0) -> dict:
    """Grouped dispatch forward+backward at a real shape with CUDA sync debug mode = error: any host
    synchronisation inside the dispatch raises. On CPU, falls back to the aten-op check."""
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.dispatch import grouped_expert_update, stacked_expert_weights
    from rina.architecture.foundation import Foundation

    cfg = FoundationConfig()
    torch.manual_seed(seed)
    m = Foundation(cfg).to(device)
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n_tokens, cfg.width, generator=g).to(device).requires_grad_()
    w = torch.rand(n_tokens, generator=g).to(device).requires_grad_()
    idx = torch.randint(0, cfg.experts, (n_tokens,), generator=g).to(device)
    valid = (torch.rand(n_tokens, generator=g) > 0.05).to(device)

    def step():
        y = grouped_expert_update(z, idx, w, valid, *stacked_expert_weights(m.experts), cfg.hidden)
        y.sum().backward()

    counts = aten_op_counts(step)
    raised = None
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            step()
        except RuntimeError as exc:
            raised = str(exc)[:300]
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
    return {**counts, "cuda_sync_error": raised, "ok": counts["host_sync_ops"] == 0 and raised is None}


def optimized_parity(device: str = "cuda", **small) -> dict:
    """FP32 acceptance of the optimized backends against the oracles, same thresholds as foundation_parity
    (atol=rtol=2e-4; parameter-gradient rel-L2 1e-3), TF32 off. Raises on any violation."""
    import dataclasses

    from rina.architecture.config import FoundationConfig

    if device == "cuda":
        _no_tf32()
    opt_cfg = dataclasses.replace(small.get("cfg") or FoundationConfig(), **OPTIMIZED_BACKENDS)
    out = {
        "operator_chunk_wy": operator_parity(device, backend="chunk_wy", **small.get("operator", {})),
        "model_optimized_vs_oracle": model_parity(
            device, opt_cfg, ref_overrides=ORACLE_BACKENDS, loss_impl="ignore_index", **small.get("model", {})
        ),
        "model_optimized_vs_baseline_chunk": model_parity(
            device,
            opt_cfg,
            ref_overrides={"expert_backend": "loop", "temporal_backend": "chunk"},
            loss_impl="ignore_index",
            **small.get("model", {}),
        ),
        "invariants_optimized": invariants(device, opt_cfg, **small.get("inv", {})),
        "dispatch_sync_free": dispatch_sync_free(device, **small.get("dispatch", {})),
    }
    out["ok"] = all(v["ok"] for v in out.values())
    if not out["ok"]:
        raise RuntimeError(json.dumps(out, indent=2, default=str))
    return out
