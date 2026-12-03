# F1 validation: what was run, and the authorised-only plans (2026-11-30)

**Nothing paid has been launched.** Plans below are proposals; each needs a separate owner authorisation bound to the plan digest (`infra/modal/plan.py::require_authorization`, an audit control, not cryptographic enforcement). Estimates are not spending caps — set a Modal workspace spend limit manually (not verifiable from here).

## 1. Executed this session (local, **exploratory, non-conforming**)

Runtime: Python 3.11, **torch 2.2.2 CPU, below the declared `torch>=2.5`**, with a local shim for `nn.RMSNorm` (absent before torch 2.4; the shim is a scratch `sitecustomize.py`, not in the repo; `nn.RMSNorm` semantics `x·rsqrt(mean(x²)+eps)·w`). These are the first neural executions of this branch's code. They do **not** replace the Linux/torch-2.15 run (§2).

| Command | Result |
| --- | --- |
| exploratory runtime: `pytest tests/unit/test_cell.py test_config.py test_temporal.py test_foundation.py` | **77 passed** |
| repo `.venv` (no torch): `pytest -q` | 177 passed, 4 skipped (torch modules skip), `ruff check .` and `ruff format --check .` clean |
| mutation check (temporary edits, reverted, file restored byte-identical) | tests failed for: reset ignored (8), padding writes state (9), chunk state decay removed (23), target mask ignores reset (5), load counts padding (10), one state shared by both loops (2), depth embedding ignored (9) |

Tests were written reference-first: an independent explicit-matrix FP64 oracle for the operator (reset by zeroing state, not via α=0) and an independent dense-expert oracle for routing.

Full-model initialisation (`research/foundation/init_report.py`; random token ids, seed 0, B=2, T=512, 5,575,944 parameters, exploratory runtime):

| | canonical | F0 control |
| --- | --- | --- |
| initial cross-entropy (ln V = 9.0109) | **9.0648** | **255.40** |
| logits std | 0.320 | 16.26 |
| α per head (mean; std over inputs) | 0.917, 0.979, 0.995, 0.9986; std 0 (input-independent, = 2^(−1/h), h=8/32/128/512) | ≈0.50; std ≈0.13 |
| β (mean) | 0.5 ×4 | ≈0.50 |
| max / min per-head state Frobenius norm after 512 tokens | 34.1 / 31.1 (finite) | 6.0 / 4.8 |
| balance loss (1.0 = uniform) / expert load range | 1.003 / 0.09–0.16 | 1.001 / 0.10–0.14 |
| gradient L2 total | 1.44 (all finite; `plastic_a` exactly 0 as predicted by zero-init `B`; router, qkv, gates, depth, `plastic_b` nonzero) | 16.05 |

The F0 control's 255.40 independently agrees with the earlier embedding-only diagnostic (255.05). Caveats: one seed, one batch of random ids, one non-conforming torch build; no claim about trained behaviour. State norms ~5× larger under multiscale retention are expected (long half-lives accumulate) and are bounded by the non-expansive update, but whether that helps or hurts learning is exactly what comparison T2 tests.

## 2. Linux CPU plan (existing jobs; no new code needed)

Prices read from modal.com/pricing on 2026-11-30 (re-verify before authorising). All jobs: `retries=0`, `block_network`, `max_containers=1`, no secrets, no data, no training.

| order | job | resources | timeout | expected / worst USD | digest (`infra/modal/jobs.py`) |
| --- | --- | --- | --- | --- | --- |
| 1 | `cpu_env_verify` | 1 core, 2 GiB | 120 s | 0.2505 / 0.2521 (includes $0.25 **unmeasured** image-build allowance) | `beaffd76…0d91` |
| 2 | `cpu_test_suite` | 2 cores, 8 GiB | 900 s | 0.0106 / 0.0396 | `d295b179…c59bfe` |

**Acceptance (all must hold):** torch version is the locked 2.15.x and `x86_64`; **zero failures and zero errors** in `pytest tests`; the neural modules are *executed, not skipped* (the job report must show `test_cell`, `test_temporal`, `test_foundation` collected with 0 skipped — the `importorskip` guard otherwise lets a missing torch pass silently; **the job body must be changed to fail on neural skips before authorisation**); this is the first run of the locked image, so an image-build failure is a legitimate, informative outcome. **Stop rule:** any failure ends the sequence; no retries. Subtotal expected ≈ $0.26, worst ≈ $0.29. If any test fails on Linux that passed locally, the Linux result governs and §1 is not cited.

## 3. A100-80GB plan (proposed new jobs; **not yet registered in `infra/modal/jobs.py`; check bodies not written**)

Prerequisite: Linux CPU plan passed. `gpu_hardware` (existing; expected $0.0443 / worst $0.2214, digest `5dddd6af…`) first, because CUDA-13 wheel vs Modal driver compatibility is **unverified**; failure ends the sequence. GPU id is `A100-80GB` only; one GPU; CPU work never gets one. Digests below are provisional — they change when the plans are finalised and registered.

| job | content | resources / timeout | expected / worst USD | provisional digest |
| --- | --- | --- | --- | --- |
| `gpu_foundation_parity` | (a) operator, real shape B=8, H=4, T=512, Dh=64, chunk 32/64/128, with resets and padding: chunk-FP32 vs FP64 oracle and vs sequential-FP32, **TF32 disabled**; (b) full model chunk vs reference, forward + gradients, FP32; (c) BF16 autocast vs FP32 on the same inputs: **record** error envelope, finiteness, route-flip rate. Random-token fixtures only | 1×A100-80GB, 2 cores, 8 GiB, 600 s | 0.1107 / 0.4428 | `7a5eab42…147e` |
| `gpu_foundation_profile` | forward/backward and one AdamW step on random-token fixtures for `interleaved/chunk`, `single/chunk`: tokens/s (non-padding, excluding compile/warm-up, reported separately), peak VRAM, per-phase time, actual billed seconds. **Profiling only: no corpus, no checkpoint saved, results discarded.** | same, 600 s | 0.1771 / 0.4428 | `3adabe6d…ee7` |

**Acceptance — parity (thresholds fixed now, before any run):** (a) FP32 operator output, state and all six gradients within atol=rtol=2e-4 of the FP64 oracle (CONTRACT §3) — report absolute and relative maxima; (b) model logits and balance within 2e-4, parameter gradients within relative-L2 1e-3 (proposal), near-tie route flips counted and reported separately, not failed; (c) BF16: finite outputs/gradients and a recorded envelope — **no accuracy pass/fail threshold exists until the envelope is measured and the owner sets one**; (d) all three F1 invariants (causality, streaming, padding invariance) re-checked on GPU. **Acceptance — profile:** completes within timeout, finite loss and gradients, numbers recorded; **no throughput threshold** (CONTRACT §3 forbids arbitrary ones). Peak VRAM must be < 40 GiB or the shapes are wrong.

**Costs:** sequence `gpu_hardware` + parity + profile: expected **$0.33**, worst case **$1.09** (every job to its timeout). Combined with the CPU plan: expected ≈ $0.59, worst ≈ $1.38. Both are far under the proposed $10 total infrastructure cap in `experimental-protocol.md`; image-build cost is the largest unknown. **Execution limits:** one job at a time; stop at first failure; no retries; `block_network`; no secrets; no data volumes mounted; owner reviews Modal billing between jobs; the optimizer step in `gpu_foundation_profile` is a weight update on random fixtures and needs its own explicit approval line in the authorisation.

## 4. Before either plan can run

1. Owner authorises each digest separately. 2. For GPU: write the two check bodies in `infra/modal/checks.py`, register in `jobs.py`, add tests (the plan arithmetic and no-GPU-for-CPU rules are already tested), re-issue digests. 3. Change `cpu_test_suite` to fail on skipped neural modules.

## 5. Linux CPU validation attempt — 2026-12-01 (owner authorised: Linux CPU only, max $0.30; **stopped at first failure**)

- Pricing re-read directly from modal.com/pricing on 2026-12-01: A100-80GB $0.000694/s, CPU $0.0000131/core-s, memory $0.00000222/GiB-s (unchanged vs `plan.py`). Locked env: `uv lock --check` consistent; lock pins torch 2.15.0, pyyaml 6.0.4, pydantic 2.14.4, pyarrow 24.0.0, pytest 9.2.0.
- Pre-launch changes: neural-skip loophole closed (`RINA_REQUIRE_TORCH=1`; `neural_suite` rejects any neural skip/failure/error/shrinkage/torch outside >=2.5,<3); image now ships the files the new tests read (`uv.lock`, `foundation.yaml`, `accounting.py`, `init_report.py`). Local rehearsal on exactly that file set: all tests pass, 0 neural skips; sole rejection = exploratory torch 2.2.2 (as intended).
- **Launched `cpu_env_verify` once** (approval bound to digest `beaffd76…0d91`, approval file kept outside the repo, written by Claude Code on the owner's in-session instruction). The image **built and a container started**, then the function failed during startup: `IndexError: 2` at `app.py` line 29 (`Path(__file__).resolve().parents[2]`), because Modal imports the module as `/root/app.py`. This is a latent defect in `infra/modal/app.py` (never executed before), not a model/test failure. I killed the hung local client; no user code ran remotely; `cpu_test_suite` was **not** launched.
- Cost: `modal billing summary` showed **$0.00** metered/billed after the attempt (may lag; image-build time is not itemised). Wall time of the attempt ≈ 18 min before I stopped it (it was retrying startup). Treat actual cost as ≤ the $0.25 build allowance but **not confirmed**; re-check the billing page.
- Fix (local only, not re-launched): the image is built only when `modal.is_local()`; regression test `test_app_module_imports_inside_the_container_layout`. Results of the Linux validation (torch 2.15 suite, init report on Linux, parameter count) therefore remain **unobtained**.

## 6. Linux CPU validation, second attempt — 2026-12-02 (stopped at first failure)

- **Reconciliation (Modal billing report, read-only):** first attempt (`ap-7PoZor…`, 2026-12-01) metered CPU $0.00326 + memory $0.00006 + network egress $0.00059 = **$0.0039**; no apps/containers were active before relaunch. `Volumes $0.24` in the monthly summary is storage on pre-existing `nz-*` volumes, offset by free storage (billed $0.00); not attributable to these jobs. Budget before relaunch: $0.30 − $0.0039 = $0.296 ≥ revised worst case $0.2917 (env $0.2521 + suite $0.0396). Bounded startup: `startup_timeout=180 s` on every Modal function plus a local 600 s / 1200 s watchdog.
- **`cpu_env_verify` PASSED** (ap-EDRosY…, ≈ seconds): Linux x86_64 (gVisor), CPython 3.11.18; torch **2.15.0** (+cu132), pydantic 2.14.4, pyyaml 6.0.4, pyarrow 24.0.0, pytest 9.2.0 — equal to `uv.lock`.
- **`cpu_test_suite` FAILED** (ap-DtCzIK…, 30 s wall): pytest **256 passed, 1 failed**, 0 skipped anywhere. Failing test: `tests/unit/test_acquisition.py::test_archive_and_idempotence` (data layer, not neural). All neural modules executed with 0 skips/0 failures: test_cell 1, test_config 12, test_temporal 30, test_foundation 39, test_gpu_checks 7. Parameter count on Linux: **5,575,944** (confirmed). Init report reproduced on Linux torch 2.15: canonical CE 9.0648 / balance 1.003 / state norm 31.1–34.1 / plastic_a grad 0.0; F0 control CE 255.4006 — identical to the exploratory values to the printed precision.
- **Cause of the failure: not confirmed** (the job report did not include the message; now fixed). Leading hypothesis: the test asserts `not os.access(path, os.W_OK)` on a 0444 file, which is always false for root, and Modal containers run as root. Unverified.
- Not yet verified on Linux because the job aborts on any failure: **recurrent operator parity** is covered by `test_temporal` (30 passed in this run), but the suite as a whole is not accepted until the failure is resolved.

## 7. Third and fourth `cpu_test_suite` attempts — 2026-12-02 (stopped at each first failure; **validation NOT passed; nothing committed**)

- **Attempt 3 (after the root-permission fix):** the failing data test was reproduced locally only as *emulated* root (`os.access` patched; real root unavailable: no sudo/Docker) — it failed on exactly the `not os.access(p, os.W_OK)` line. Fix: `assert_read_only_archive` asserts `stat.S_IMODE == 0o444` always and `os.access` only when `geteuid() != 0`; regression tests: passes under emulated root, and an `0o644` file is detected even as root. Whole `test_acquisition.py` also passes with root emulated (37 passed). Whether it passes on real root in Modal is **not yet shown**.
- **Remote result: lost.** The job ran to completion (30 s) but the client raised `DeserializationError: 'torch' module is not available in the local environment`: the success path returned `torch.__version__` (a `TorchVersion` str subclass, pickled by reference to torch). The pytest outcome of that run was therefore **not observed** and must not be cited. Same latent bug existed in `gpu_hardware`. Fix: every remote job returns `checks.plain(...)` (JSON round-trip); tests: `test_remote_results_are_plain_builtin_types`, `test_every_remote_job_returns_through_plain`.
- Approval digest `42c8af15…` equals the current `cpu_test_suite` plan (plan fields unchanged). The digest covers plan fields, **not** the executable code; code scope changes (failure messages, `plain`, root-aware test) are not bound by it.
- Consumption (Modal billing report, lags): see final report; budget remains far above the $0.0396 worst case of one more suite run.


## 8. Final Linux CPU validation — **PASSED** (2026-12-02)
Record: `research/foundation/linux-cpu-validation.json` (plain JSON; the complete job result). Approval bound **plan digest** `42c8af15…cdef` and **source-tree digest** `2465d7ae95672ba7d71f04817c7c7d4b8ebb19ebe4266669e92e1a1893c3138b` (63 files: exactly the image file set, `checks.source_digest`), base commit recorded in the approval. The container recomputed the digest over `/repo` and it **equals** the approved value; the local tree was re-hashed after the run and is unchanged. Evidence files live outside the digested set, so committing them does not alter the tested source.
- Runtime: Linux x86_64, CPython 3.11.18, **torch 2.15.0+cu132** (the locked version); `torch>=2.5,<3` satisfied.
- Suite: **264 passed, 0 failed, 0 errors, 0 skipped** (no neural skips; no non-neural skips). Neural modules: test_cell 1, test_config 12, test_temporal 30 (operator parity: chunk vs sequential vs independent FP64 oracle, gradients, resets, padding, streaming), test_foundation 39, test_gpu_checks 8.
- Canonical parameter count **5,575,944** (also asserted by the job).
- Initialization report reproduced on Linux torch 2.15, identical to the exploratory values: canonical CE 9.0648 (ln V 9.0109), balance 1.003, state Frobenius norm 31.1–34.1, α per head 0.917/0.979/0.995/0.9986, `plastic_a` gradient exactly 0; F0 control CE 255.4006.
- The earlier root-permission failure is resolved on real root in Modal (`test_archive_and_idempotence` passes; exact 0o444 mode asserted).
- **Consumption:** itemised Modal metering for the attempts on 2026-12-01/02: $0.0039 (first), $0.0010 (failed suite), $0.0010 (lost-result suite); `cpu_env_verify` and this final run were not yet itemised (billing lags) — upper bounds from their timeouts: ≈$0.002 and ≤$0.0396. Cumulative worst case ≈ **$0.048 ≪ $0.30**; monthly summary billed $0.00 (free credits). Re-check the Modal billing page for the final figure.
- **Not covered (unchanged):** all A100 checks (parity, BF16 calibration/acceptance) remain registered but **not run**; no training; corpus still 0; BF16 thresholds do not exist.


## 9. A100-80GB sequence — `gpu_hardware` → `gpu_foundation_parity` → `gpu_bf16_calibration` (2026-12-02) — **all three completed; BF16 acceptance and profiling NOT launched**
Authorised: A100-80GB only, cumulative GPU cap $1.10 (all-timeouts worst cases sum to $1.1070, $0.007 over; enforced sequentially instead: before each launch, remaining budget ≥ that job's worst case — it held: remaining ≥ $1.03 before the last job). No optimizer step, no training, no data, no retries.
Evidence: `research/foundation/gpu/{gpu_hardware,gpu_foundation_parity,gpu_bf16_calibration}.json` (complete job outputs + approval digests) and `research/foundation/bf16_thresholds.json`.
**Tested source tree:** sha256 `f820484f659447fbf970fb85fc2bb1fae363590853f8a9ea1365311cccf20ba7` (63 files); the container recomputed it and it equals the approved value for every job. Relative to the CPU-validated `f550794`: `src/`, `configs/`, `accounting.py`, `init_report.py`, `pyproject.toml`, `uv.lock` are **byte-identical**; only `infra/modal/{app,checks}.py` and `tests/unit/test_infra_jobs.py` changed (remote source verification, CUDA smoke test, JSON output). The Linux CPU suite was **not** re-run on this exact tree.
- **`gpu_hardware` PASSED:** NVIDIA A100-SXM4-80GB, 81,920 MiB, driver 620.70.06, CUDA runtime 13.2, torch 2.15.0+cu132 (locked). FP32 and BF16 matmul kernels launch and return finite values — the previously-unverified CUDA-13-wheel/driver compatibility is now **verified on this host**.
- **`gpu_foundation_parity` PASSED** (FP32, TF32 off, real shapes B=8,H=4,T=512,Dh=64, resets + interior/right padding): chunk 32/64/128 vs FP64 oracle, and chunk 32 vs FP32 sequential — max absolute error: outputs 4.8e-7 (5.4e-7 vs FP32-sequential), state 1.8e-7 (3.6e-7), gradients q 3.8e-6, k 7.6e-6, v 9.5e-7, α 7.6e-6, β 4.8e-6, state0 0; all within the preregistered atol=rtol=2e-4 (≥25× margin). `max_rel` values in the JSON (up to 4.6 for grad_k, 59 for logits) arise from near-zero reference elements; the acceptance rule is `|a−b| ≤ atol + rtol·|b|`, which holds everywhere. Full model (5,575,944 params), chunk vs sequential backend: logits max abs 1.8e-6, state 9.5e-7, balance 0, **route flips 0/0**, worst parameter-gradient relative L2 9.2e-7 (`loop_norm.weight`; limit 1e-3). Invariants on GPU: causality 3.6e-7, streaming 1.5e-6, padding invariance 1.3e-6 (limit 2e-4).
- **`gpu_bf16_calibration` COMPLETED** (seeds 0,1,2; measurement only; BF16 autocast vs FP32, same weights/inputs, canonical init, B=8,T=512; recurrence/gates/router/loss kept FP32). Ranges over seeds: logits rel-L2 2.2–2.3e-2; logits max-abs 0.41–0.73; |ΔCE| 2.4e-5–9.6e-5; state rel-L2 1.1–2.1e-2; |Δbalance| 0.7–1.5e-5; **route-flip fraction 0.47–0.62%**; gradient rel-L2 global 3.2–3.5e-2, worst single parameter 9.5–9.6e-2. All finite. **Derived thresholds (preregistered rule, unmodified: 2.0 × max over calibration seeds, floors 1e-3 for route flips else 1e-6):** logits_rel_l2 0.04665, logits_max_abs 1.46, ce_abs_diff 1.926e-4, state_rel_l2 0.04129, balance_abs_diff 3.08e-5, route_flip_frac 0.01238, grad_rel_l2_global 0.07045, grad_rel_l2_max_param 0.1926. The job's thresholds equal an independent local recomputation and pass `validate_threshold_file`. Caveat: calibrated **at initialisation only** (untrained weights); thresholds may not transfer to trained weights.
- **Consumption:** client wall 72 s + 16 s + 15 s = 103 s; upper bound at the full A100+2 CPU+8 GiB rate = **$0.076** (billing report, which lags, itemised A100 $0.0042 so far; monthly summary billed $0.00 against free credits). Cumulative GPU spend ≪ $1.10. No apps/containers active afterwards.
- **Not done / blockers:** `gpu_bf16_acceptance` (needs separate authorisation; it will use disjoint seeds 100–102 and refuses to run unless `bf16_thresholds.json` equals the rule applied to the recorded calibration — this file now exists); profiling (optimizer step) not registered; the CPU suite on the exact GPU-tested tree; no data/tokenizer; trained-weight behaviour unknown.


## 10. CPU suite on the GPU-tested tree, then BF16 acceptance (2026-12-02) — CPU **PASSED**, BF16 acceptance **FAILED** (stopped; no relaxation, no recalibration)
Both runs bound to source-tree sha256 `f820484f659447fbf970fb85fc2bb1fae363590853f8a9ea1365311cccf20ba7` (63 files), base commit `9a239c3`; approval also bound the frozen thresholds file `bf16_thresholds.json` sha256 `f3d709c2…51df`. Evidence: `research/foundation/linux-cpu-validation-gpu-tree.json`, `research/foundation/gpu/gpu_bf16_acceptance.json`.
- **Pricing check before launch:** A100-80GB is now **$0.000747/s** (was $0.000694 in `plan.py`; CPU and memory unchanged). `plan.py` was **not** updated (it is inside the digested tree). At the new price the all-timeouts worst case of the two jobs is ≈$0.514, $0.014 above the $0.50 cap; enforced sequentially (acceptance launched only with ≥ its $0.4747 worst case remaining — true).
- **CPU suite PASSED** on the exact GPU-tested tree: torch 2.15.0+cu132, **266 passed, 0 failed, 0 skipped**; remote digest equals approved; parameter count 5,575,944; init report identical (CE 9.0648, balance 1.003, state norm 31.1–34.1).
- **`gpu_bf16_acceptance` FAILED** on A100-80GB (seeds 100, 101, 102, disjoint from calibration; thresholds equal the frozen file). One violation in 24 checks: **seed 101, `grad_rel_l2_max_param` = 0.2142 > 0.1926 (111% of threshold; 2.22× the calibration maximum 0.0963, vs the rule's 2.0×)**.

| metric | threshold | seed 100 | seed 101 | seed 102 | worst / threshold | calibration max |
|---|---|---|---|---|---|---|
| logits rel-L2 | 0.04665 | 0.02114 | 0.02969 | 0.03307 | 0.709 | 0.02333 |
| logits max-abs | 1.460 | 0.5299 | 1.003 | 0.7323 | 0.687 | 0.730 |
| \|ΔCE\| | 1.926e-4 | 4.10e-5 | 8.87e-5 | 1.898e-4 | **0.985** | 9.63e-5 |
| state rel-L2 | 0.04129 | 0.00642 | 0.00788 | 0.01668 | 0.404 | 0.02065 |
| \|Δbalance\| | 3.08e-5 | 2.5e-6 | 2.35e-5 | 3.6e-6 | 0.764 | 1.54e-5 |
| route-flip fraction | 0.01238 | 0.00562 | 0.00603 | 0.00970 | 0.783 | 0.00619 |
| gradient rel-L2 (global) | 0.07045 | 0.03043 | 0.07024 | 0.05115 | **0.997** | 0.03522 |
| gradient rel-L2 (worst parameter) | 0.1926 | 0.0804 | **0.2142** | 0.1560 | **1.112 ✗** | 0.0963 |

Reading (facts, not a verdict on BF16): routing differences are small and within limits (0.56–0.97% of token-loop decisions differ from FP32); logits and state errors have comfortable margin; **gradient error is the binding quantity** and is heavy-tailed across seeds — the global gradient error on seed 101 (0.07024) sits at 99.7% of its limit and |ΔCE| on seed 102 at 98.5%, i.e. three of eight metrics are within 2% of or above their limits on at least one acceptance seed. Three calibration seeds were evidently too few to bound the tail at 2×. **The preregistered rule and thresholds are unchanged; this acceptance is recorded as failed.** Any new rule (more calibration seeds, a different multiplier) would be a new preregistration and requires a fresh disjoint acceptance seed set; that is an owner decision and has not been made.
- **Consumption (Modal billing report; lags):** CPU suite $0.0011; acceptance (A100 ≈8 s billed $0.0056 + CPU/memory $0.0004) ≈ $0.0059 — about **$0.007** itemised for this stage, against the $0.50 cap; no apps/containers active. Cumulative A100 spend across all stages remains ≪ $1.10.
- **Not done:** profiling, optimizer updates, training; no change to architecture, repository structure or parameter budget.


## 11. Decision: FP32 is the accepted precision; BF16 deferred (2026-12-02) — and the FP32 profiling job (prepared, NOT launched)
**Precision decision (owner):** FP32 (TF32 off) is the accepted precision for RINA Genesis. BF16 remains experimental/deferred; the failed acceptance (§10) stands, thresholds and rule are untouched, no further BF16 diagnostics will be run. Baseline `e3997e9`.
**What the BF16 investigation established (stopped on owner instruction; one exploratory datum only).** The recorded A100 acceptance output contains metric values only — it does **not** record the offending parameter's name nor gradient norms, so the affected parameter is **not identified from conforming evidence**. One exploratory CPU run (torch 2.2.2 + shim, non-conforming, not CUDA, seed 101 only; 2 of 3 seeds were not completed) gave: global gradient error 0.0704 (A100: 0.0702), worst parameters `experts.7.up.weight` 0.218, `experts.7.gate.weight` 0.198, `experts.4.*` 0.185–0.191, `experts.7.down.weight` 0.189 (A100 worst-parameter value: 0.2142; FP32 gradient norms ~0.015–0.027, i.e. small-gradient expert weights); route flips 0.40% and 0.80% of tokens in loops 1–2. With BF16 numerics but the FP32 routing decisions forced, those expert-weight errors fell to 0.069–0.077 (≈2.5–3× lower), consistent with routing discontinuities (top-1 flips send a token's gradient to a different expert) dominating the worst-parameter error. Not conclusive: single seed, CPU, and the forced-routing variant also removes the router's gradient path, so its `depth`/global figures are not comparable and are not used. No claim about CUDA beyond the A100 numbers in §10.

**FP32 profiling job** — `gpu_fp32_profile` (plan sha256 `b0e348170758386c9d31b13c1ff719467dc481acdd01b8eb0b1ac3064be32eed`), body `checks.fp32_profile`. FP32, TF32 off, 1×A100-80GB, 2 cores, 16 GiB, **no optimizer constructed** (asserted by a test), random-token test tensors only, no data, no retries, no network, no checkpoint. Measures: forward / backward / forward+backward / inference-forward latency (CUDA events; median/min/max over 10 iterations after 3 warmups), tokens/s, parameter bytes and peak allocated memory (after forward; through backward), at (batch,seq) = (8,512) [the validated shape], (16,512), (8,1024); an operator table (top 20 by self device time, 3 steps, with device-busy fraction to expose launch-bound Python routing loops) at (8,512); and chunk vs reference-backend time. Starts with `gpu_hardware()` and `verify_source()`.
**Isolated optimizer step** — `gpu_fp32_optimizer_step` (plan sha256 `a357989c9804a90211db61e121c4cd7c255940f42a5c51915c08f73ea0a01023`): AdamW step latency and optimizer-state memory on a throwaway random-init model; nothing saved or trained. It is a **separate job needing its own authorization and is NOT included in the profiling authorization below.**

**Cost at current pricing** (modal.com/pricing re-read 2026-12-02: A100-80GB **$0.000747/s**, CPU $0.0000131/core-s, memory $0.00000222/GiB-s; `plan.py` updated, its test updated; existing plan digests unchanged because pricing is not a plan field): per-second rate for the profile job = 0.000747 + 2×0.0000131 + 16×0.00000222 = $0.000809.
| job | expected (est.) | worst case (timeout) |
|---|---|---|
| `gpu_fp32_profile` (est 240 s, timeout 600 s) | **$0.194** | **$0.485** |
| `gpu_fp32_optimizer_step` (est 90 s, timeout 300 s) — separate | $0.073 | $0.243 |
(For reference at the new price: `gpu_hardware` worst $0.237; parity/calibration/acceptance worst $0.475 each.) Estimates, not spending caps; billing lags.

**Limits of the preparation:** the CPU-logic path of both bodies is tested; the CUDA-event and CUDA-profiler branches execute for the first time on the A100. If they fail the job fails fast (a first failure costs seconds) and I stop.

**Exact authorization required to run profiling** (the owner's approval JSON must carry `plan_sha256` = the digest above, and — via this repo's run path — `source_tree_sha256` = the tree digest below, for the working tree at commit time):
1. Run `gpu_fp32_profile` once, on A100-80GB only, no retries, FP32 only, **no optimizer step, no training, no data**.
2. Cumulative cap: **$0.50** (covers the $0.485 worst case; expected ≈ $0.19).
3. Stop at first failure; no relaunch without new approval.
4. Commit raw result JSON bound to the source-tree digest.
An optimizer-step measurement needs a separate sentence of authorization naming `gpu_fp32_optimizer_step` (+ $0.25 cap) and is optional for closing F1.


## 12. FP32 profiling result and F1 closure (2026-12-02) — PASSED
Raw evidence: `research/foundation/gpu/gpu_fp32_profile.json`. One execution, A100-SXM4-80GB, torch 2.15.0+cu132, FP32 (TF32 off), no optimizer, no data, no retries; plan `b0e34817…2eed`; source-tree sha256 `b945e45e6b51b8ce4d5465fcc2f5b3c1e56f4cf09d66d3a8085a1925cc6af1bd` (commit `7eee7cd`), recomputed in the container and equal to the approved value. Client wall 30 s; itemised A100 billing $0.0040 (billing lags; upper bound at the full rate ≈ $0.025) against the $0.50 cap.

| (batch, seq) | fwd ms | bwd ms | fwd+bwd ms | inference fwd ms | train tok/s | inference tok/s | peak mem fwd / fwd+bwd |
|---|---|---|---|---|---|---|---|
| (8, 512) | 14.9 | 34.5 | 49.4 | 12.6 | 82,847 | 326,344 | 0.70 / 0.83 GiB |
| (16, 512) | 17.2 | 39.7 | 56.9 | 14.6 | **144,053** | 561,995 | 1.39 / 1.64 GiB |
| (8, 1024) | 24.3 | 62.6 | 86.9 | 20.6 | 94,295 | 397,674 | 1.39 / 1.64 GiB |
Parameters 21.3 MiB (FP32). Medians over 10 iterations after 3 warmups.

- **Launch-bound, not compute-bound:** doubling the batch (8→16 at seq 512) costs only +15% time (49.4→56.9 ms) for +74% throughput; device-busy fraction at (8,512) is **54%** over 3 profiled steps. The Python per-expert routing loops and many small kernels dominate; larger batches amortise them. The top operators are `aten::mm` 13.7% and `aten::bmm` 8.3% of device time, `copy_` 4.1%, elementwise ops each 2–4%; no single kernel dominates (the profile is flat).
- **Memory is far from binding:** ≤1.64 GiB peak at these shapes on an 80 GB device.
- **Chunk backend is 16.9× faster than the reference backend** (834 ms vs 49.4 ms fwd+bwd at (8,512)).
- Not measured: GPU utilisation from `nvidia-smi` sampling (the device-busy fraction from the profiler is the utilisation measure); optimizer step (separate job, not authorised, not run); BF16.
- **Planning consequence (arithmetic, not a training result):** at ~144k tokens/s FP32 forward+backward (optimizer excluded), 112 M tokens (20 tokens/parameter) is ≈13 min of A100 time (≈$0.6 at $0.000809/s) and 1 B tokens ≈ 2 h (≈$5.6). Compute is not the bottleneck for a first checkpoint; **data is**.

**F1 is closed.** Canonical architecture `research/architecture.md`; validated: Linux CPU suite (266/0/0, §10), A100 FP32 operator/model parity and invariants (§9), FP32 profile (this section). **FP32 is the validated precision; BF16 is deferred** (acceptance failed 1/24, §10). Not validated and not claimed: any learning behaviour (no data, no optimizer step has ever been run), BF16, the optimizer step cost.


## 13. Optimization milestone (OPT-01..04): local validation done, A100 jobs prepared — **NOT launched** (2026-12-02)
Details, equivalence proofs and measured/estimated split: `research/foundation/optimization.md`. Base commit `d660152`.
- **Executed (local, exploratory torch 2.2.2 CPU + shim, non-conforming):** 372 passed / 3 skipped (2 need `modal`, 1 platform alias); new `test_optimized.py` 69 passed; repo `.venv`: 220 passed / 5 skipped, infra jobs 15 passed with modal; ruff check + format clean; 10 of 11 mutations caught (the survivor is an equivalent mutant). `cpu_test_suite` now also requires `test_optimized` (≥69 executed) and raised floors for temporal (40), foundation (55), gpu_checks (15).
- **Not executed:** Linux torch 2.15 CPU suite on this tree; any A100 job. No GPU number for the optimized backends exists.

| order | job | body | plan sha256 | expected / worst USD (A100 $0.000747/s + 2 cores + 16 GiB = $0.000809/s) |
|---|---|---|---|---|
| 1 | `gpu_opt_parity` | `checks.optimized_parity` — FP32 TF32-off parity of `chunk_wy`, grouped dispatch, `ignore_index` loss vs oracles (2e-4; grad rel-L2 1e-3; same parameter set), invariants, sync-free dispatch under `set_sync_debug_mode("error")` | `44e8800f0e5ef4667027fa1b0d589f6f1de0b7275bcc1b68f1c8bba6284f022d` | 0.0728 / 0.2426 |
| 2 | `gpu_fp32_sweep` | `checks.fp32_sweep` — memory-bounded batch 8…256 × chunk 32/64/128 sweep, baseline vs optimized + ablations, supervised tokens/s, cold step, syncs, launches; no optimizer | `75e5b10cbba26361e87c896deb465d9f851aa1385cc771b8b089756c72f1a4ac` | 0.3882 / 0.7278 |

Source-tree digest of the tested tree (`checks.source_digest`, 70 files): **`d20ecd923b7ac1c558ce7d443defd7184edc3d6924d3669ead8c07f60d79c2a0`** (recompute at commit time; `run_job` refuses a mismatch). Pricing as re-read 2026-12-02 (§11); re-verify before approving. Estimates are not caps.

**Exact authorization required** (approval JSON with `plan_sha256`, `source_tree_sha256`, `approver`, run via `modal run infra/modal/app.py::run_job --job <name> --authorization <file>`):
1. Run `gpu_opt_parity` once on A100-80GB only, FP32 (TF32 off), no retries, no optimizer, no data. Stop at first failure.
2. Only if 1 passes: run `gpu_fp32_sweep` once under the same conditions.
3. Cumulative cap **$1.00** (sum of worst cases $0.971; expected ≈ $0.46). Commit both raw result JSONs bound to the source-tree digest.
Switching any default backend after the results is a separate owner decision.


## 14. OPT-01..04 GPU acceptance (2026-12-02/03) — `gpu_opt_parity` **PASSED**, `gpu_fp32_sweep` completed
Full record: `research/foundation/acceptance.md`. Raw: `gpu/gpu_opt_parity.json`, `gpu/gpu_fp32_sweep.json`. Source tree sha256 `43b6f427a5f29d8358eba4d693158a0c9ba389f123ed6d79e429f81ac7ed280f` (70 files, commit `a8fefdd`), recomputed in the container and equal; plans `44e8800f…022d` and `75e5b10c…a4ac` (unchanged). One execution each, A100-SXM4-80GB, torch 2.15.0+cu132, FP32 TF32 off, no optimizer, no data, no retries. Preflight fixed a real gradient-accumulation bug in `release_unrouted_expert_grads` (now `ExpertActivity`), added AdamW-equivalence tests, enforced the memory budget in every sweep phase (guard + allocator cap) and measured device busy time as an interval union.
- Parity: every sub-gate passed; logits ≤1.8e-6, worst parameter-gradient rel-L2 1.2e-6, 0 route flips, sync-free dispatch under sync-debug "error".
- Sweep: optimized 2.06× faster than baseline at B16 C64 (3.04× at C32), parity in throughput at B64, **slower at B≥128** (0.86× at B256) where the baseline is already ≥91% device-busy; `chunk_wy` (1.85× at B16, 1.01× at B256) and `ignore_index` (1.01–1.03×) never slower. Best measured: 355,811 supervised tokens/s (`loop`+`chunk`+`ignore_index`, B256 C64). 700k exploratory target not reached.
- Cost (billing report, may lag): $0.00908 + $0.10285 = **$0.11193** of the $1.00 cap.
- Not run: conforming Linux CPU suite on this tree (prepared; separate authorization, plan `42c8af15…cdef`). Defaults unchanged; switching them is an owner decision.
