"""The six independently authorized Modal validation jobs (M01.3 §8). Imports no cloud SDK.

Nothing here trains a model. Each plan's SHA-256 (``JobPlan.digest``) is what an
authorization file must quote; changing any field invalidates old approvals.
Cost = per-second list prices (see plan.py) x resources x time; image build time
and Volume operations are NOT priced precisely, hence ``est_extra_infra_usd``
is a labelled guess, not a measurement.
"""

from __future__ import annotations

from infra.modal.plan import GPU_ID_A100_80GB, JobPlan

# Unmeasured allowance for the first image build (torch + CUDA wheels are multi-GB). Re-measure after the first run.
IMAGE_BUILD_ALLOWANCE_USD = 0.25

JOBS: dict[str, JobPlan] = {
    "cpu_env_verify": JobPlan(
        "cpu-env-verify",
        "cpu",
        None,
        0,
        1.0,
        2.0,
        30,
        120,
        0,
        IMAGE_BUILD_ALLOWANCE_USD,
        0.0,
        "prints interpreter/package versions and exits; fails if torch/pydantic/pyarrow are missing; no retries",
    ),
    "cpu_test_suite": JobPlan(
        "cpu-test-suite",
        "cpu",
        None,
        0,
        2.0,
        8.0,
        240,
        900,
        0,
        0.0,
        0.0,
        "runs the full pytest suite incl. tests/unit/test_cell.py on CPU; hard timeout 900 s; no retries",
    ),
    "volume_integrity": JobPlan(
        "volume-integrity",
        "cpu",
        None,
        0,
        1.0,
        2.0,
        60,
        300,
        0,
        0.0,
        0.001,
        "writes 1 MiB to scratch volume nz-scratch, commits, a second container reloads and checks SHA-256; no retries",
    ),
    "gpu_hardware": JobPlan(
        "gpu-hardware-verify",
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
        "asserts device is A100 with >=75 GiB; prints properties/nvidia-smi and exits; no retries",
    ),
    "gpu_bf16": JobPlan(
        "gpu-bf16-verify",
        "gpu",
        GPU_ID_A100_80GB,
        1,
        2.0,
        8.0,
        45,
        300,
        0,
        0.0,
        0.0,
        "bf16 support flag + one 1024x1024 matmul error check; exits; no retries",
    ),
    "gpu_cell_fwd_bwd": JobPlan(
        "gpu-cell-fwd-bwd",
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
        "64-step forward/backward of RecursiveCell in fp32 and bf16; no optimizer, no weight update, no data",
    ),
}
