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


SOURCE_DIRS = ("tests", "src", "infra")
SOURCE_FILES = (
    "pyproject.toml",
    "uv.lock",
    "data/registry/sources.yaml",
    "configs/models/foundation.yaml",
    "research/foundation/accounting.py",
    "research/foundation/init_report.py",
)
_SKIP_PARTS = {"__pycache__", ".DS_Store"}


def source_digest(root: Path) -> dict:
    """SHA-256 over exactly the files the Modal image ships (path + per-file digest, sorted). Identical on the
    local tree and on /repo in the container, so a result can be bound to the exact source that was tested."""
    root = Path(root)
    paths = [root / f for f in SOURCE_FILES]
    for d in SOURCE_DIRS:
        paths += [p for p in (root / d).rglob("*") if p.is_file()]
    entries = []
    for p in paths:
        rel = p.relative_to(root).as_posix()
        if _SKIP_PARTS & set(p.parts) or p.suffix == ".pyc" or ".egg-info" in rel:
            continue
        entries.append(f"{rel}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n")
    entries.sort()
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
    }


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


def gpu_hardware() -> dict:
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
    for dtype in (torch.float32, torch.bfloat16):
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
NEURAL_MODULES = ("test_cell", "test_config", "test_temporal", "test_foundation", "test_gpu_checks")
# Minimum executed tests per neural module (observed locally at registration time); guards against silent shrinkage.
MIN_EXECUTED = {"test_cell": 1, "test_config": 10, "test_temporal": 30, "test_foundation": 35, "test_gpu_checks": 5}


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


def neural_suite(repo: Path, expected_source_sha256: str | None = None) -> dict:
    """Run the complete suite with torch REQUIRED, reject any neural skip, then reproduce the init report."""
    import torch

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
        "problems": problems,
        "torch": str(torch.__version__),
        "parameters": params,
        "source_tree": src,
        "totals": {k: sum(d[k] for d in summary["per_module"].values()) for k in ("executed", "skipped", "failed")},
        "summary": summary["per_module"],
        "non_neural_skips": [x for x in summary["skipped"] if x.split("::")[0] not in NEURAL_MODULES],
        "pytest_tail": "\n".join(proc.stdout.splitlines()[-8:]),
        "init_report": report.stdout,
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


def operator_parity(device: str, batch=8, heads=4, seq=512, dim=64, chunks=(32, 64, 128), seed=0) -> dict:
    """FP32 chunk vs FP64 sequential oracle (and vs FP32 sequential): outputs, state and all six gradients."""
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
        y, s, gr = run(torch.float32, "chunk", chunk)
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


def _models(device: str, cfg, seed: int):
    import dataclasses

    import torch

    from rina.architecture.foundation import Foundation

    torch.manual_seed(seed)
    chunk = Foundation(cfg).to(device)
    ref = Foundation(dataclasses.replace(cfg, temporal_backend="reference")).to(device)
    ref.load_state_dict(chunk.state_dict())
    return chunk, ref


def _route_capture(model):
    store: list = []
    handle = model.router.register_forward_hook(lambda mod, i, o, s=store: s.append(o.detach().argmax(-1)))
    return store, handle


def model_parity(device: str, cfg=None, batch=8, seq=512, seed=0) -> dict:
    """Full model, FP32: chunk vs sequential backend (logits, state, balance, load, gradients, route flips)."""

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import foundation_loss

    cfg = cfg or FoundationConfig()
    chunk, ref = _models(device, cfg, seed)
    ids, valid, reset = (x.to(device) for x in _fixture(seed, batch, seq, cfg.vocab))
    res, routes, grads = [], [], []
    for m in (chunk, ref):
        routes.append(_route_capture(m)[0])
        logits, state, bal, load = m(ids, reset=reset, valid=valid)
        total, _ = foundation_loss(logits, bal, ids, valid, reset)
        total.backward()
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
    worst = max((_rel_l2(grads[0][n], grads[1][n]), n) for n in grads[0] if float(grads[1][n].norm()) > 0)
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
