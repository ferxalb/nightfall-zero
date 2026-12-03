# OPT-05 — adaptive execution and training readiness (2026-12-02) — prepared, NOT launched

Status: **implemented and locally validated on the exploratory CPU runtime only; nothing paid was run; no default
changed; no push.** Labels: **[M]** measured (where), **[D]** derived, **[A]** archived evidence, **[U]** unverified.
Base `d6da0e9`; owner commits `0eeef54` (CLAUDE.md/README) and `1efa652` (owner-committed part of this work, mid-session).

## 1. Implemented changes (all opt-in; defaults reproduce the A100-validated path)

| flag | values (default first) | what |
|---|---|---|
| `expert_backend` | `loop`, **`loop_fused`**, `grouped` | `loop_fused`: same loop, rows, order, `nonzero`, `index_copy` as the oracle; 2 fused projections per routed expert, built lazily from that expert's own parameters, shared by both loops (no block replication). An unrouted expert never enters the graph, so it gets `grad=None` with no release needed. |
| `grouped_select` | `onehot`, **`index`** | block weights copied by index instead of a one-hot matmul. Custom `_SelectRows` keeps the one-hot GEMM as the backward (deterministic accumulation over repeated indices; `index_select`'s own backward would use colliding float atomics). Forward and backward are **bit-identical** to `onehot` [M, CPU, FP32+FP64, `torch.equal`]. |
| `grouped_layout` | `v1`, **`v2`** | ranks come from ONE 1-D scan instead of a column scan of an [N,E] one-hot. Tokens are scattered to unique slots with `index_copy`, replacing a gather through a heavily repeated "empty-slot" index whose backward is an accumulating `index_put`. Output is read with `index_select` (unique indices). The static block bound is tightened to ⌊(N + min(E,N)(M−1))/M⌋ (proved by the identity in `block_bound`; attained, exhaustive test). |
| `grouped_blocks_per_expert` | `8` | block-size rule parameter (padding vs weight-materialization trade-off) |
| `rina.training.step` | — | `train_step` = zero_grad → (forward, loss, backward, ExpertActivity) per microbatch → release (grouped only) → AdamW; `checkpoint_state` / `restore_checkpoint` (architecture must match; execution fields may change at resume) |
| `rina.architecture.policy` | not wired | reversible static backend selection (§6) |

Unchanged: parameter ownership (per-expert, stable/plastic), state_dict keys, 5,575,944 parameters (asserted for
every backend combination), ExpertActivity semantics, routing code, tolerances.

**Semantic finding (accumulation).** CE under gradient accumulation is made exact by count re-weighting. The
balance term is a product of batch means, so with K > 1 microbatches it is the valid-weighted mean of per-call
balances, not the balance of the concatenated batch. This is documented in `step.py` and quantified by a test.
Comparisons of accumulation strategies are exact for CE only.

### Correctness evidence (all run BEFORE the owner asked to stop local runs; none run after)

Runtime: exploratory torch 2.2.2 CPU + scratch `nn.RMSNorm` shim (**non-conforming**, as in `acceptance.md`) and the
repo `.venv` (no torch).

| command | result |
|---|---|
| neural + policy modules (cell, config, temporal, foundation, gpu_checks, optimized, opt05_dispatch, train_step, opt05_jobs, policy) | **503 passed, 0 failed** |
| repo `.venv`: `pytest -q --ignore=tests/unit/test_cell.py` | **230 passed, 8 skipped** (torch modules) |
| `ruff check .` | clean |
| 12 mutations (restored, sha256-verified) | **all caught**: v2 rank off-by-one (40 fail), `_SelectRows` backward (101), bound too tight (25), v2 padding unmasked (40), fused plastic path dropped (48), fused eager cache (unrouted expert in the graph) (1), accumulation weights (8), resume without optimizer state (4), resume without architecture guard (1), grouped release skipped in the step (2), policy median-only (2), policy ignores the validated set (1) |

Coverage: FP64 1e-12 values and gradients vs the oracle for every new dispatch, over 4 routings × 6 (N, M) × padding;
repeated-index backward equals the explicit per-expert sum, is bitwise reproducible, and passes gradcheck; v2 slots
equal v1 slots and are unique; no host-sync aten op in any grouped variant; any `index_add` in their backward
scatters to unique rows; full-model parity (interleaved/single, both loss impls), streaming, collapsed/empty
routing, AdamW FP64 accumulation equivalence with inactive experts holding moments (both `zero_grad` modes) for
`grouped_v2` and `loop_fused`; train step: K=1 equals the canonical objective + AdamW bitwise; CE accumulation exact
(K = 2, 4, every backend); checkpoint/resume **bitwise identical** to uninterrupted (every backend, CPU);
cross-backend resume; architecture mismatch refused.

## 2. Remaining synchronizations

**Exact fit to the recorded A100 counts [A: `gpu/gpu_fp32_sweep.json`, D: arithmetic]:** syncs per fwd+bwd step =
16·[loop expert backend] + 2 × (number of `torch.linalg.solve_triangular` calls per forward).

- Baseline: 16 `nonzero` + 2 × 2 loops × T/C chunks gives 80 / 48 / 32 at C = 32 / 64 / 128. Measured: 80 / 48 / 32.
- `chunk_wy_only`: 16 + 2 × 2 = 20. Measured: 20.
- `grouped_only`: 0 + 32 = 32. Measured: 32.
- `optimized`: 0 + 2 × 2 × 1 = **4**, at every chunk. Measured: 4.

So the 4 remaining syncs are **one per triangular solve, in forward and in backward, once per temporal call
(2 loops)**. They are inside model execution, not at a measurement boundary. The mechanism inside the solver
(host-side setup of the batched cuBLAS trsm path) is **[U]**. `gpu_opt05_parity` confirms it three ways: sync-debug
warning locations, profiler sync/memcpy calls attributed to their parent op chain, and the isolated solve vs the
whole `chunk_wy` operator.

The 4 syncs could only be removed by replacing the exact solver, for example with a nilpotent-product inverse. That
changes rounding and needs new parity, so they are **retained**. Their cost at B ≥ 64 (busy ≥ 0.96) is negligible.

| sync | class | action |
|---|---|---|
| CUDA event `.synchronize()` / `torch.cuda.synchronize()` in harnesses | measurement boundary, mandatory | none |
| 4 × `solve_triangular` (fwd + bwd, 2 loops) | inside model; solver-imposed | retained (no tolerance-safe replacement) |
| 16 × `nonzero` in `loop` / `loop_fused` | inside model, routing-dependent | inherent to the loop backends; use `grouped` where faster |
| `ExpertActivity` release, 1 host read per optimizer step | mandatory for grouped AdamW semantics | the step skips it for loop backends |
| trainer: `loss.item()` logging, pageable H2D batch copies | avoidable | log every k steps; pinned memory + `non_blocking=True` |

## 3. Benchmark matrix and FLOP accounting

**Not measured yet** (needs `gpu_exec_matrix`). Matrix: A = loop+chunk+reference, B = loop+chunk+ignore_index,
**C = loop+chunk_wy+ignore_index (priority)**, D = grouped(onehot,v1)+chunk_wy+ignore_index, E = grouped(index,v2)+…,
F = loop_fused+…; B ∈ {256,128,64,32,16}, T 512, chunk 64 then 128. Every variant uses identical weights (same seed)
and identical inputs. Each is measured in 5 rotated rounds × 5 back-to-back steps; uncertainty = spread across rounds.
Speedup vs A is reported as median plus conservative [min(A)/max(V), max(A)/min(V)]. Per-operator attribution
(aten self device time, coverage vs interval-union busy) for A, D, E at B256.

**Diagnosis of the large-batch grouped regression [D, hypothesis, to be confirmed by `grouped_components`].** The
measured gap is huge for its FLOPs: grouped-only forward is +48 ms at B256 (146.8 vs 98.4 ms), but padding is only
≈2.8% of step FLOPs (below). v1 ranks tokens with `cumsum(dim=0)` over an int64 [N, 8] one-hot. A scan along a
non-innermost dimension with only 8 columns has 8-way parallelism and N serial steps, which grows linearly with N.
That matches ≈1.05× at B16 and ≈0.67× forward at B256. Its backward also gathers through an index repeated for every
empty slot (≈16k duplicates at B256), which forces a serialized accumulation. v2 removes both. The parity job times
each stage in isolation (v1 vs v2 at N = 8192 and 131072).

Grouped dispatch, per loop forward, canonical expert (P = 401,408 fused parameters, 2P = 0.803 MFLOP/row) [D]:

| N (batch) | M | blocks v1 / v2 | computed rows v1 / v2 | padding FLOP share of step, v1 / v2 | weight copy v1 / v2 | one-hot select (fwd, and again bwd) |
|---|---|---|---|---|---|---|
| 8,192 (B16) | 128 | 72 / 71 | +12.5% / +10.9% | 2.8% / 2.5% | 115.6 / 114.0 MB | 0.46 GFLOP → 0 with `index` (copy only) |
| 131,072 (B256) | 2048 | 72 / 71 | +12.5% / +10.9% | 2.8% / 2.5% | 115.6 / 114.0 MB | 0.46 GFLOP → 0 |

Step total: 21.38 MFLOP/token (6 × 3,563,520 MAC, `accounting.py`) → 2.80 TFLOP at B256. Padding = 16,384 (v1) /
14,336 (v2) rows × 0.803 MFLOP × 3 (fwd+bwd) × 2 loops. Activations saved per loop at B256 (FP32):
blocks 151 MB, gate/up/A output 613 MB, weight copies 115 MB.

`loop_fused`: same expert FLOPs as `loop`; 2 instead of 5 projection GEMMs per routed expert per loop (forward); fused-weight copies 1.6 MB per routed expert. No change in syncs (16).

## 4. Authorization plans (dry run; pricing as of 2026-12-02, not re-read this session; re-verify before approving)

Source tree (78 files) sha256 **`86294d9933d3a3b83015e9b5ba77164a6107acebb5a114b09eeb447dde80e7b8`** (`source_digest`,
working tree at the time of this report; it changes with any further edit under tests/ src/ infra/).

| job | plan sha256 | expected | worst | order / gate |
|---|---|---|---|---|
| `cpu_test_suite` (Linux, torch ≥2.5,<3, zero neural skips, new floors) | `42c8af15…cdef` | $0.0106 | $0.0396 | 1 |
| `gpu_opt05_parity` | `11ad6222…1faf` | $0.0970 | $0.3397 | 2; raises on any violation |
| `gpu_exec_matrix` | `321d76f6…d430` | $0.4367 | $0.7278 | 3, only if 2 passed |
| `gpu_train_step` (constructs AdamW; separate) | `9d4d0148…dbbd7` | $0.0970 | $0.3397 | 4, independent |
| **total** | | **$0.641** | **$1.447** | |

The worst case exceeds the previous $1.00 cap. Approving 1–3 only gives a $1.108 worst case. Each approval file must
bind plan sha256, source sha256, approver, one run and 0 retries
(`modal run infra/modal/app.py::run_job --job <name> --authorization <file>`).

## 5. F2 training-readiness blockers (read 2026-12-02)

1. **Corpus: 0 approved, 0 frozen snapshots** (`rina.data.cli status`). The GovInfo pilot has 200 documents
   extracted; the review sample is 50, all undecided (`scripts/f2_review.py status`). Owner review → signed family
   rule → `f2_review.py freeze` → `verify-snapshot`. Nothing was admitted automatically.
2. **No tokenizer.** Gate B: fit on the train split only, after val/test are frozen. It needs an owner decision on
   the implementation (from-scratch byte-level BPE; any library is a new dependency) and re-decides O2 (vocab 8192).
3. **No packer.** Documents → [B,T] with `reset` at document starts and `valid` for padding (R3–R5). It must read only
   `load_snapshot`.
4. **No trainer loop, LR schedule, eval protocol or Gate D baselines.** `train_step` + checkpoint are the minimum
   pieces; schedule and evaluation are not designed.
5. A100 evidence for the new backends and for full optimizer steps (§4) is still missing.

**Minimum trainer integration plan (not implemented):**
`load_snapshot(dir)` → train split → tokenizer (frozen artifact on Volume `nz-tokenizers`) → packer (seeded order,
reset/valid masks) → `select_execution(batch, 512, calibration, device)` once, recorded in the run manifest →
`build(cfg)` → loop `train_step` (pinned host batches, no per-step `.item()`) → `checkpoint_state` to `nz-checkpoints`
every k steps → val CE on the frozen val split. A separate owner authorization is required, and H1–H3 and the
architectural experiments stay separate from execution choices.

## 6. Backend selection criteria (prepared; not promoted)

`rina.architecture.policy.select_execution`, once per run, static:
- Explicit override wins.
- Only executions with A100 parity evidence are eligible.
- A candidate must beat canonical in **every** pairing of repeated measurements by more than 3%.
- Between measured batches, one execution must pass at both neighbours.
- No extrapolation outside the measured range.
- Device and precision must match.
- The measured peak memory, scaled to the batch, must fit the budget.

On the recorded sweep (min/max of 10 iterations as the uncertainty proxy) the rule picks grouped + chunk_wy +
ignore_index at B8–32 (chunk 128 at B16) and canonical at B ≥ 48. The crossover comes from the data, not from a
threshold [D, `test_policy.py`]. The real calibration is built from `gpu_exec_matrix` with `calibration_from_matrix`.
Expected recommendation once measured: C (or F/E if they beat it beyond uncertainty) for B ≥ 64, D/E for B ≤ 32;
**to be decided by the measurements, not by this text.** Promotion to a canonical default requires owner approval.

## 7. Acceptance attempt 2026-12-02 — STOPPED at gate 1

Pre-flight was verified. The source tree sha256 equals `86294d99…80e7b8` (78 files). All 4 plan digests matched §4.
Modal list prices were re-read and are unchanged. The worst case is $1.4467, within the $1.50 cap. Approval files
were written outside Git.

`cpu_test_suite` **FAILED** (exit 1). 0 tests ran because pytest collection errored: `tests/unit/test_f2_review.py`
imports `scripts.f2_review`, but `infra/modal/app.py` does not add `scripts/` to the image. The model itself was
not at fault: `init_report` ran and the parameter count is 5,575,944 [M, Modal, torch 2.15.0+cu132]. The 3 GPU jobs were **not run**. Billed cost was
not read yet (`modal billing report`). Raw output: `opt05/cpu_test_suite.log`, `opt05/runs.json`.

Fix needed (owner decision; it changes the source digest, so all four plans need new approval files): add
`scripts/` to the image, or make the test importable without it. Then rerun from gate 1.
