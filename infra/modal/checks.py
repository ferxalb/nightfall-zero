"""Verification routines executed *inside* Modal jobs. Imports no cloud SDK.

They are plain functions so the logic is unit-testable locally (the torch ones
need torch). None of them trains a model, updates weights, or touches data.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import os
import platform
import subprocess
import sys
from pathlib import Path

REQUIRED_PACKAGES = ("torch", "pydantic", "pyyaml", "pyarrow", "pytest")
A100_80GB_MIN_BYTES = 75 * 2**30  # an A100-40GB reports ~40 GiB; 80 GB parts report ~79 GiB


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
