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
        "full pytest suite with RINA_REQUIRE_TORCH=1 (any neural skip, failure, error, shrinkage or torch outside "
        ">=2.5,<3 fails the job), then init_report and the 5,575,944 parameter check; hard timeout 900 s; no retries",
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
    "gpu_foundation_parity": JobPlan(
        "gpu-foundation-parity",
        "gpu",
        GPU_ID_A100_80GB,
        1,
        2.0,
        8.0,
        150,
        600,
        0,
        0.0,
        0.0,
        "FP32 (TF32 off) chunk vs FP64/sequential operator parity, full-model backend parity and invariants on "
        "random-token fixtures; thresholds fixed in checks.py; no optimizer, no data, no weight update; no retries",
    ),
    "gpu_bf16_calibration": JobPlan(
        "gpu-bf16-calibration",
        "gpu",
        GPU_ID_A100_80GB,
        1,
        2.0,
        8.0,
        150,
        600,
        0,
        0.0,
        0.0,
        "CALIBRATION ONLY: records the BF16-vs-FP32 error envelope on seeds 0-2; applies no threshold (fails only "
        "on non-finite values); no optimizer, no data; no retries",
    ),
    "gpu_bf16_acceptance": JobPlan(
        "gpu-bf16-acceptance",
        "gpu",
        GPU_ID_A100_80GB,
        1,
        2.0,
        8.0,
        150,
        600,
        0,
        0.0,
        0.0,
        "ACCEPTANCE on disjoint seeds 100-102 against thresholds that must equal the pre-registered function of a "
        "recorded calibration (refuses to run otherwise); no optimizer, no data; no retries",
    ),
    "gpu_fp32_profile": JobPlan(
        "gpu-fp32-profile",
        "gpu",
        GPU_ID_A100_80GB,
        1,
        2.0,
        16.0,
        240,
        600,
        0,
        0.0,
        0.0,
        "MEASUREMENT ONLY: FP32 (TF32 off) forward/backward latency, throughput, peak memory and operator table at "
        "(8,512), (16,512), (8,1024) plus the reference-backend comparison; NO optimizer is constructed; random-token "
        "test tensors only; no data; no retries",
    ),
    "gpu_fp32_optimizer_step": JobPlan(
        "gpu-fp32-optimizer-step",
        "gpu",
        GPU_ID_A100_80GB,
        1,
        2.0,
        16.0,
        90,
        300,
        0,
        0.0,
        0.0,
        "SEPARATE authorization: times AdamW steps on a throwaway random-init model with random-token tensors; "
        "no checkpoint written, no data, nothing trained or kept; no retries",
    ),
    "gpu_opt_parity": JobPlan(
        "gpu-opt-parity",
        "gpu",
        GPU_ID_A100_80GB,
        1,
        2.0,
        16.0,
        90,
        300,
        0,
        0.0,
        0.0,
        "PARITY ONLY: optimized backends (grouped expert dispatch, chunk_wy operator, ignore_index loss) vs the "
        "oracles at real shapes, FP32 (TF32 off), thresholds of gpu_foundation_parity; grouped dispatch run under "
        "CUDA sync-debug 'error'; raises on any violation; no optimizer; random-token test tensors; no data; "
        "no retries",
    ),
    "gpu_fp32_sweep": JobPlan(
        "gpu-fp32-sweep",
        "gpu",
        GPU_ID_A100_80GB,
        1,
        2.0,
        16.0,
        480,
        900,
        0,
        0.0,
        0.0,
        "MEASUREMENT ONLY: FP32 (TF32 off) batch 8..256 x chunk 32/64/128 sweep (memory-bounded at 60 GiB "
        "predicted peak, stops on OOM, 420 s internal time budget) for baseline vs optimized backends plus "
        "ablations; NO optimizer; random-token test tensors only; no data; no retries",
    ),
}
