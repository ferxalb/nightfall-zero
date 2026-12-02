# Modal validation plan (M01.3 §8) — 2026-11-30 — **NOTHING HAS BEEN LAUNCHED; no paid execution authorised**

Definitions: `infra/modal/jobs.py` (plans + digests), `infra/modal/checks.py` (job bodies), `infra/modal/app.py` (functions; `run_job` entrypoint).
Gate: `modal run infra/modal/app.py::run_job --job <name> --authorization <file>`; `<file>` = JSON `{"plan_sha256": "<digest below>", "approver": "<owner name>"}` written **by the owner**.
An approval for one job's digest is rejected for any other job (tested). Dry run (no cloud): `modal run infra/modal/app.py::plan_all`.

## Verified inputs (2026-11-30)

- **Prices** (modal.com/pricing, read by a subagent; first 40k of 50k chars verbatim): A100-80GB `$0.000694/sec`; CPU `$0.0000131/core/sec` (physical core = 2 vCPU; min 0.125 core); memory `$0.00000222/GiB/sec`; Starter plan `$0 + compute/month`, `$30/month free credits`. These equal the constants in `infra/modal/plan.py`. Billing-granularity/rounding rule and idle `scaledown` billing were **not** confirmed verbatim (summary said "billed by the second"; containers stay up 60 s after last input by default and that time is billed — *unverified*, hence the worst-case uses the full timeout only).
- **GPU id:** docs (`/docs/guide/gpu`): "To specifically request an 80 GB A100, use the string `A100-80GB`." and "Modal may automatically upgrade a `gpu="A100"` request to run on an 80 GB A100" → plain `"A100"` is ambiguous; we always pass `A100-80GB`, and `gpu_hardware` asserts name contains A100 **and** ≥75 GiB.
- **SDK 1.6.4 (installed, introspected):** `Image.uv_sync(uv_project_dir, extras=[…], frozen=True, extra_options=…)` exists (image is now built from `uv.lock`); `App.function` has `block_network`, `gpu`, `retries`, `timeout`, `max_containers`; it has **no `cidr_allowlist`**. `modal.com/docs/guide/networking` returned 404.
- **Not verified:** NVIDIA driver/CUDA version on Modal hosts (not on the pages read). The locked torch 2.15.0 pulls `cuda-toolkit 13.2.2` / `nvidia-*-cu13` wheels; if the host driver is older than CUDA 13 needs, `torch.cuda.is_available()` fails — jobs `gpu_*` would then fail at ≈ cost of the timeout-capped second(s) and tell us this (that is a purpose of the check). **The image has never been built**; build failures (e.g. `uv_sync` with `--no-install-project`, `add_local_*` ordering) are possible.

## Jobs (all `retries=0`, `block_network=True`, `max_containers=1`, no secrets, no training, no data)

| job | kind | resources | timeout | expected | est. cost (expected / worst) | termination / success condition | plan sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cpu_env_verify` | CPU | 1 core, 2 GiB | 120 s | 30 s | $0.2505 / $0.2521 *(includes $0.25 unmeasured first-image-build allowance)* | prints versions; fails unless torch/pydantic/pyarrow/pyyaml/pytest present and `x86_64` | `beaffd76e20a31a4735d578420dfb9ef43feffbcd5a55e8f1f017c20e4f00d91` |
| `cpu_test_suite` | CPU | 2 cores, 8 GiB | 900 s | 240 s | $0.0106 / $0.0396 | full `pytest tests` with `RINA_REQUIRE_TORCH=1`; **fails on any neural skip, failure, error, shrinkage below per-module minimums, or torch outside >=2.5,<3**; then `init_report.py` and the 5,575,944 parameter check (revised 2026-12-01, digest changed) | `42c8af15803080439bbe20e61ac45e044e4fb1548208e47249ed4c64d590cdef` |
| `volume_integrity` | CPU | 1 core, 2 GiB | 300 s | 60 s | $0.0011 / $0.0053 (+ negligible storage) | write 1 MiB to `nz-scratch`, `commit()`, second container `reload()`s and SHA-256 must match | `8b3e24ab6cf2b4654a6f8b6f60a3172a23eddf7151a109fcd159f31f0c777483` |
| `gpu_hardware` | GPU 1×A100-80GB | 2 cores, 8 GiB | 300 s | 60 s | $0.0443 / $0.2214 | asserts A100 & ≥75 GiB; prints props + `nvidia-smi` | `5dddd6af41162ff29eb349f2f7edf33f19dc27856ca35b3563a8febddd5b6714` |
| `gpu_bf16` | GPU 1×A100-80GB | 2 cores, 8 GiB | 300 s | 45 s | $0.0332 / $0.2214 | `is_bf16_supported()` and 1024² matmul rel-err < 5e-2 and finite | `12a19d63fd9a36d7f0194233ef8bc714f8f6027205bfbf18f14f29097d7fce81` |
| `gpu_cell_fwd_bwd` | GPU 1×A100-80GB | 2 cores, 8 GiB | 300 s | 60 s | $0.0443 / $0.2214 | 64-step fwd/bwd of `RecursiveCell(256,16)` fp32 & bf16; all grads present & finite; **no optimizer, no weight update** | `6c6bf03db7d24eeb80a6e2a0709debfbaf8d5a1f05a7536af54c8573953a0c58` |

Expected all-six total ≈ **$0.38**, worst case (every job to timeout, no retries) ≈ **$0.99**, **plus unmeasured image-build cost** (allowance above is a guess; torch + CUDA wheels are multi-GB). Estimates are not spending caps. Retry policy: none; termination: Modal `timeout` kills the container; a failed assertion fails the call. Recommended order: `cpu_env_verify` → `cpu_test_suite` → `volume_integrity` → `gpu_hardware` → `gpu_bf16` → `gpu_cell_fwd_bwd` (stop at first failure). CPU jobs never request a GPU (validated).
Volumes: `nz-scratch` is created on first use (`create_if_missing`); the existing `nz-*` data volumes are not mounted by these jobs. Monitor Modal's dashboard billing after each job; check the workspace spend limit manually (not verified here).

## Local equivalent already done (free)

Hash-pinned Linux x86-64 install plan resolved offline from `uv.lock` (`uv pip install --dry-run --require-hashes --python-platform x86_64-manylinux_2_28`: all 1263 hashed requirements resolve; **nothing was downloaded or executed**). No Docker/Podman on this machine, so no local Linux run was possible.

## Added 2026-12-01 — Foundation GPU checks (registered, **not launched, not authorised**)

`gpu_foundation_parity` (`6355717c…b08a`), `gpu_bf16_calibration` (`fb6d46b5…a9cc`), `gpu_bf16_acceptance` (`12e1621e…4e65`): each 1×A100-80GB, 2 cores, 8 GiB, timeout 600 s, expected $0.1107 / worst $0.4428, no retries, no network, no data, no optimizer. Bodies: `infra/modal/checks.py`. Each starts with `gpu_hardware()` and fails unless the device is an A100 with ≥75 GiB. BF16 calibration (seeds 0–2) only *records*; acceptance (seeds 100–102) refuses to run unless `research/foundation/bf16_thresholds.json` equals `derive_bf16_thresholds()` of the recorded calibration (rule fixed in code: 2.0× calibration max, floors 1e-3 for route flips else 1e-6). `gpu_foundation_profile` (contains an optimizer step) is **not** registered.


## FP32 profiling jobs (registered 2026-12-02, not launched; pricing re-read 2026-12-02)
A100-80GB is now **$0.000747/s** (CPU and memory unchanged; `plan.py` updated). `gpu_fp32_profile` (`b0e34817…2eed`): 1×A100-80GB, 2 cores, 16 GiB, timeout 600 s, expected $0.194 / worst $0.485, no optimizer. `gpu_fp32_optimizer_step` (`a357989c…1023`): timeout 300 s, expected $0.073 / worst $0.243, separate authorization. With the new price the earlier A100 job worst cases are: parity/calibration/acceptance $0.475 each, `gpu_hardware` $0.237. See `research/foundation/validation-plan.md` §11 for the exact authorization text.
