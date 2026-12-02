# F1 validation: what was run, and the authorised-only plans (2026-11-30)

**Nothing paid has been launched.** Plans below are proposals; each needs a separate owner authorisation bound to the plan digest (`infra/modal/plan.py::require_authorization`, an audit control, not cryptographic enforcement). Estimates are not spending caps — set a Modal workspace spend limit manually (not verifiable from here).

## 1. Executed this session (local, **exploratory, non-conforming**)
Runtime: Python 3.11, **torch 2.2.2 CPU, below the declared `torch>=2.5`**, with a local shim for `nn.RMSNorm` (absent before torch 2.4; the shim is a scratch `sitecustomize.py`, not in the repo; `nn.RMSNorm` semantics `x·rsqrt(mean(x²)+eps)·w`). These are the first neural executions of this branch's code. They do **not** replace the Linux/torch-2.15 run (§2).

| Command | Result |
|---|---|
| exploratory runtime: `pytest tests/unit/test_cell.py test_config.py test_temporal.py test_foundation.py` | **77 passed** |
| repo `.venv` (no torch): `pytest -q` | 177 passed, 4 skipped (torch modules skip), `ruff check .` and `ruff format --check .` clean |
| mutation check (temporary edits, reverted, file restored byte-identical) | tests failed for: reset ignored (8), padding writes state (9), chunk state decay removed (23), target mask ignores reset (5), load counts padding (10), one state shared by both loops (2), depth embedding ignored (9) |

Tests were written reference-first: an independent explicit-matrix FP64 oracle for the operator (reset by zeroing state, not via α=0) and an independent dense-expert oracle for routing.

Full-model initialisation (`research/foundation/init_report.py`; random token ids, seed 0, B=2, T=512, 5,575,944 parameters, exploratory runtime):

| | canonical | F0 control |
|---|---|---|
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
|---|---|---|---|---|---|
| 1 | `cpu_env_verify` | 1 core, 2 GiB | 120 s | 0.2505 / 0.2521 (includes $0.25 **unmeasured** image-build allowance) | `beaffd76…0d91` |
| 2 | `cpu_test_suite` | 2 cores, 8 GiB | 900 s | 0.0106 / 0.0396 | `d295b179…c59bfe` |

**Acceptance (all must hold):** torch version is the locked 2.15.x and `x86_64`; **zero failures and zero errors** in `pytest tests`; the neural modules are *executed, not skipped* (the job report must show `test_cell`, `test_temporal`, `test_foundation` collected with 0 skipped — the `importorskip` guard otherwise lets a missing torch pass silently; **the job body must be changed to fail on neural skips before authorisation**); this is the first run of the locked image, so an image-build failure is a legitimate, informative outcome. **Stop rule:** any failure ends the sequence; no retries. Subtotal expected ≈ $0.26, worst ≈ $0.29. If any test fails on Linux that passed locally, the Linux result governs and §1 is not cited.

## 3. A100-80GB plan (proposed new jobs; **not yet registered in `infra/modal/jobs.py`; check bodies not written**)
Prerequisite: Linux CPU plan passed. `gpu_hardware` (existing; expected $0.0443 / worst $0.2214, digest `5dddd6af…`) first, because CUDA-13 wheel vs Modal driver compatibility is **unverified**; failure ends the sequence. GPU id is `A100-80GB` only; one GPU; CPU work never gets one. Digests below are provisional — they change when the plans are finalised and registered.

| job | content | resources / timeout | expected / worst USD | provisional digest |
|---|---|---|---|---|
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
