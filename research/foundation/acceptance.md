# OPT-01..04 GPU acceptance (2026-12-02/03) — parity PASSED, sweep completed; defaults unchanged

Status: **A100 parity of the optimized backends passed; the FP32 throughput sweep ran once and completed. No acceptance gate
failed.** Canonical defaults stay `expert_backend=loop`, `temporal_backend=chunk`, `foundation_loss(impl="reference")`:
switching any default is a separate owner decision (§6). No optimizer update, training, corpus access, BF16, TF32 or
compilation was used. Labels: **[M]** measured (where), **[D]** derived, **[V]** read in a primary source, **[U]** unverified.

## 0. Preflight (verified)

- Base `40b8ef0` (main). Working tree before work: owner edit to `README.md`; `CLAUDE.md` was edited by the owner during
  the session. Both left untouched and uncommitted.
- Pricing re-read 2026-12-02 at modal.com/pricing (reader subagent, verbatim part): A100 80 GB **$0.000747/s**, CPU
  $0.0000131/core/s, memory $0.00000222/GiB/s, unchanged from `plan.py`. Region selection (1.15–1.75×) and Sandbox
  non-preemptible (3×) multipliers were seen only in the summarised part of the page. They do not apply: `app.py` pins
  no region and the jobs are Functions.
- Plans unchanged: `gpu_opt_parity` `44e8800f…022d` ($0.0728 expected / $0.2426 worst), `gpu_fp32_sweep` `75e5b10c…a4ac`
  ($0.3882 / $0.7278). Sum of worst cases $0.9704 ≤ the $1.00 cap.
- Source tree for both runs: sha256 **`43b6f427a5f29d8358eba4d693158a0c9ba389f123ed6d79e429f81ac7ed280f`** (70 files),
  commit `a8fefdd`. The container recomputed it and found it equal, for both jobs. Approval files, outside Git, bind
  plan sha256, source sha256, approver (owner authorization message 2026-12-02), base commit, one run, 0 retries,
  A100-80GB, FP32/TF32 off and the $1.00 cap.

### Preflight correctness fixes (commit `a8fefdd`; the only code changes)

1. **Gradient accumulation (real bug in the previous API).** `release_unrouted_expert_grads(load)` took one forward
   call's `load`. Under accumulation that sets `grad=None` on experts that received tokens only in an earlier
   microbatch, which silently drops real gradients. Fixed with `ExpertActivity` (`model.expert_activity()` after
   `zero_grad`, then `.add(load)` for every microbatch). It takes an OR over all loops and microbatches on the device
   and does one host read at release. It also records which experts had `grad=None` at the start of the step, so it
   reproduces the oracle under both `zero_grad(set_to_none=True)` (stays `None`: AdamW skips the expert, with no moment
   update, weight decay or step count) and `set_to_none=False` (keeps the zero tensor, as the oracle does). Passing a
   single `load` is still accepted for single-forward steps.
2. **AdamW equivalence tests** (FP64, 1e-12). Three AdamW steps (weight decay 0.1) with two microbatches × two
   loops, comparing loop and grouped:
   - Step 1 activates every expert.
   - Step 2 routes experts 0 and 1 only in the first microbatch and expert 2 only in the last. Expert 3, which already
     has moments, gets no tokens.
   - Step 3 leaves experts 1 and 2 inactive while they hold moments.

   Parameters, `exp_avg`, `exp_avg_sq`, `step` and the `None`-sets match in both `zero_grad` modes. A negative control
   shows the old last-microbatch usage diverges. A full-model FP32 two-microbatch test covers the same `None`-sets,
   gradients (5e-4) and AdamW state structure; there the never-routed expert stays bit-identical.
3. **Memory limits in every sweep phase.** `memory_guard` runs before every configuration: batch ascent, chunk sweep
   and ablations. It predicts linearly from the closest measured all-phase peak and scales up for a larger chunk or a
   different variant. The CUDA caching allocator is capped at the budget
   (`set_per_process_memory_fraction(60 GiB / total)`). Each row records and checks its peak over **all** phases
   (timing, inference, op count, sync count, profiler).
4. **Device busy time without double counting.** Busy time is the **union** of device-event intervals, reported with
   the raw sum, overlap, device span, kernels vs memcpy/memset, and the runtime launch and sync calls in one step (the
   harness's own sync is subtracted). A local check caught a span bug (end taken from the latest start, not the latest
   end); it was fixed and tested before launch.

Mutation checks (temporary edits, restored byte-identical), all caught: release ignoring the start-of-step snapshot
(1 test failing), no accumulation across microbatches (2), last loop only (2), guard without chunk/cross-variant
scaling (2).

### Local tests (actually run)

| runtime | command | result |
|---|---|---|
| repo `.venv` (no torch, modal 1.6.4) | `pytest -q --ignore=tests/unit/test_cell.py` | **220 passed, 5 skipped** (torch modules) |
| exploratory torch 2.2.2 CPU + scratch `nn.RMSNorm` shim (**non-conforming**) | `RINA_REQUIRE_TORCH=1 pytest` on the 6 neural modules | **201 passed, 0 skipped** (cell 1, config 12, temporal 40, foundation 55, gpu_checks 19, optimized 74) |
| — | `ruff check .` / `ruff format --check .` | clean / 100 files formatted |

**Conforming Linux CPU validation: prepared, not run.** The `cpu_test_suite` floors were raised to gpu_checks ≥19 and
optimized ≥74, and the job requires torch ≥2.5,<3 with zero neural skips. It is a paid Modal job (plan `42c8af15…cdef`,
$0.0106 expected / $0.0396 worst) that was not in this authorization. The exploratory CPU numbers above are not
canonical acceptance.

## 1. `gpu_opt_parity` — PASSED (raw: `gpu/gpu_opt_parity.json`)

One execution, NVIDIA A100-SXM4-80GB, torch 2.15.0+cu132, FP32, TF32 off. Every sub-gate passed:

- `chunk_wy` against the FP64 oracle at chunks 32/64/128 (y, state, gradients of q, k, v, α, β, s₀) and against FP32
  sequential.
- Optimized model against the full oracle (loop + reference temporal), and against the baseline (loop + chunk):
  - logits max abs 1.76e-6 / 1.79e-6 (gate 2e-4)
  - state 1.07e-6 / 4.9e-7
  - balance 1.2e-7
  - **0 route flips** in both loops
  - identical gradient-parameter sets
  - worst parameter-gradient rel-L2 1.20e-6 / 9.9e-7 (gate 1e-3)
- Invariants: causal 0.0, streaming 1.4e-6, padding 1.5e-6.
- Grouped dispatch at N=8192 under `set_sync_debug_mode("error")`: no error, 0 host-sync aten ops.

## 2. `gpu_fp32_sweep` — completed (raw: `gpu/gpu_fp32_sweep.json`)

One execution, same device and runtime. Internal elapsed 131.7 s; 26 configurations; **nothing skipped**; max all-phase
peak 28.02 GiB (cap 60 GiB, allocator fraction 0.757). Medians over 10 iterations after 3 warm-ups; at batch ≥64 the
min–max spread is ≤0.4% (≤7.4% at batch 8). Throughput counts all B·T tokens; *supervised* tokens are the
`target_mask` count. Seq 512; "kern" = device kernels per training step; busy = interval-union device time / wall
(one profiled step).

| variant | B | C | fwd ms | bwd ms | f+b ms | inf ms | tok/s | **sup tok/s** | peak GiB | kernels | CUDA syncs | busy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 8 | 64 | 15.5 | 35.9 | 51.5 | 13.3 | 79,547 | 68,263 | 0.83 | 4,104 | 49 | 0.28 |
| baseline | 16 | 64 | 20.7 | 48.3 | 69.0 | 18.3 | 118,729 | 101,974 | 1.64 | 4,168 | 48 | 0.40 |
| baseline | 32 | 64 | 24.6 | 56.5 | 81.2 | 20.2 | 201,888 | 174,434 | 3.26 | 4,154 | 48 | 0.54 |
| baseline | 64 | 64 | 31.1 | 75.5 | 106.6 | 26.5 | 307,311 | 264,668 | 6.47 | 4,250 | 48 | 0.75 |
| baseline | 128 | 64 | 51.7 | 125.3 | 177.0 | 45.7 | 370,219 | 319,196 | 12.91 | 4,234 | 48 | 0.91 |
| baseline | 256 | 64 | 98.4 | 229.3 | 327.7 | 86.6 | 399,979 | 344,410 | 25.79 | 4,271 | 48 | 0.95 |
| optimized | 8 | 64 | 9.5 | 15.5 | 25.1 | 8.2 | 163,145 | 140,004 | 1.06 | 1,166 | 4 | 0.60 |
| optimized | 16 | 64 | 12.0 | 21.6 | 33.6 | 11.0 | 244,085 | 209,641 | 1.89 | 1,164 | 4 | 0.79 |
| optimized | 32 | 64 | 20.1 | 35.9 | 56.0 | 19.1 | 292,582 | 252,795 | 3.54 | 1,166 | 4 | 0.91 |
| optimized | 64 | 64 | 37.6 | 65.6 | 103.2 | 35.8 | 317,394 | 273,352 | 6.83 | 1,166 | 4 | 0.96 |
| optimized | 128 | 64 | 72.0 | 124.9 | 196.9 | 69.0 | 332,879 | 287,002 | 13.41 | 1,170 | 4 | 0.98 |
| optimized | 256 | 64 | 142.0 | 239.4 | 381.3 | 135.6 | 343,707 | 295,955 | 26.58 | 1,173 | 4 | 0.99 |
| baseline | 16 | 32 | 31.6 | 82.9 | 114.5 | 27.8 | 71,574 | 61,474 | 1.60 | 7,144 | 80 | 0.31 |
| baseline | 16 | 128 | 15.7 | 32.1 | 47.9 | 13.5 | 170,894 | 146,779 | 1.74 | 2,744 | 32 | 0.53 |
| baseline | 256 | 32 | 102.8 | 259.1 | 361.9 | 90.9 | 362,207 | 311,885 | 25.21 | 7,247 | 80 | 0.91 |
| baseline | 256 | 128 | 103.2 | 227.4 | 330.3 | 91.0 | 396,835 | 341,702 | 27.33 | 2,847 | 32 | 0.97 |
| optimized | 16 | 32 | 13.3 | 24.2 | 37.6 | 12.1 | 217,804 | 187,069 | 1.86 | 1,564 | 4 | 0.71 |
| optimized | 16 | 128 | 11.6 | 20.9 | 32.6 | 11.0 | 251,604 | 216,100 | 1.98 | 980 | 4 | 0.83 |
| optimized | 256 | 32 | 143.7 | 252.9 | 396.5 | 137.3 | 330,598 | 284,668 | 26.24 | 1,573 | 4 | 0.99 |
| optimized | 256 | 128 | 148.3 | 243.4 | 391.7 | 141.8 | 334,606 | 288,118 | 28.02 | 989 | 4 | 0.99 |
| grouped_only | 16 | 64 | 19.0 | 46.5 | 65.5 | 16.7 | 125,038 | 107,394 | 1.87 | 3,400 | 32 | 0.46 |
| chunk_wy_only | 16 | 64 | 13.0 | 24.3 | 37.3 | 11.3 | 219,642 | 188,647 | 1.66 | 1,936 | 20 | 0.61 |
| loss_only | 16 | 64 | 20.5 | 47.9 | 68.4 | 18.1 | 119,787 | 102,884 | 1.64 | 4,164 | 48 | 0.40 |
| grouped_only | 256 | 64 | 146.8 | 253.0 | 399.8 | 135.3 | 327,843 | 282,295 | 26.31 | 3,411 | 32 | 0.96 |
| chunk_wy_only | 256 | 64 | 99.1 | 224.5 | 323.6 | 87.2 | 405,004 | 348,736 | 26.05 | 2,039 | 20 | 0.98 |
| loss_only | 256 | 64 | 94.0 | 223.3 | 317.2 | 87.1 | 413,220 | **355,811** | 25.82 | 4,265 | 48 | 0.95 |

Other measurements:
- Kernel launches: runtime `cudaLaunchKernel`-family calls equal the kernel count in every row.
- Device-event overlap is 0 in every row (single stream), so union equals sum.
- The span utilization (busy / device span) is within 0.03 of busy/wall.
- CUDA-reported sync events equal `cudaStreamSynchronize` calls.
- Host-sync aten ops per step: baseline 16, every row with `grouped` 0.
- The optimized path still shows **4 CUDA syncs per step**. These are not from any aten op on the host-sync list; their
  source was not identified in this run.

**Speedup at identical shapes (fwd+bwd, baseline / variant)** [M]:

| shape | optimized | grouped only | chunk_wy only | loss only |
|---|---|---|---|---|
| B8 C64 | **2.05×** | — | — | — |
| B16 C32 | **3.04×** | — | — | — |
| B16 C64 | **2.06×** | 1.05× | **1.85×** | 1.01× |
| B16 C128 | 1.47× | — | — | — |
| B32 C64 | 1.45× | — | — | — |
| B64 C64 | 1.03× | — | — | — |
| B128 C64 | **0.90×** (slower) | — | — | — |
| B256 C32 / C64 / C128 | 0.91× / **0.86×** / 0.84× | 0.82× | 1.01× | 1.03× |

## 3. Reading (facts first, then interpretation)

- **The optimizations do what they target, and only that.** Launches fell 72% (4,168 → 1,164 kernels at B16 C64) and
  host syncs 48 → 4. Device busy rose from 0.40 to 0.79. Below about B=64, step time halves.
- **The regime flips with batch.** The baseline itself becomes device-bound: busy 0.91 at B128, 0.95 at B256. Once it
  is, there is no launch overhead left to remove. From then on, the extra device work in grouped dispatch dominates:
  grouped-only forward is 0.67× and inference 0.64× of baseline at B256. `chunk_wy` (1.01×) and `ignore_index`
  (1.03×) are never slower than baseline at any measured shape.
- **Correction to the archived profile [M].** Measured busy at baseline B8 is **0.28** against the recorded 0.54, as
  predicted (≈0.27) from the double-counting found in `_operator_table`. The 0.54 in `gpu_fp32_profile.json` is
  superseded for interpretation; the file stays unedited.
- **Host variance.** Today's baseline at B16 is 69.0 ms against 56.9 ms on 2026-12-02 (a different container). In the
  launch-bound regime absolute numbers move with the host CPU, so only within-run ratios are compared.
- **Exploratory CPU op counts are not comparable** to the CUDA aten counts: 25,836 on CPU vs 6,105 on CUDA for the
  same baseline step, because dispatch and decompositions differ by device. They were never a GPU claim.
- **700k supervised tokens/s (exploratory) was not reached.** The best measured is **355,811** supervised (413,220
  total) tokens/s, from `loss_only` at B256 C64: 51% of the target. At that point the device is ≥95% busy.
  [D] 413k tok/s × 21.4 MFLOP/token (architecture §6) ≈ 8.8 TFLOP/s ≈ 45% of the FP32 non-tensor peak (19.5 TFLOPS,
  vendor figure [U]). A further 1.7× would need almost all remaining device time to become GEMM-efficient. With TF32
  off, the earlier estimate stands: 700k is probably out of reach in FP32.

## 4. Best validated combination (by regime; every backend below is A100-parity-validated)

- **Small batch / streaming / latency (B ≤ 32, N ≤ 16k tokens per step):** full `optimized`
  (`grouped` + `chunk_wy` + `ignore_index`), best chunk 128 at B16 (32.6 ms, 216,100 supervised tokens/s;
  2.06× at C64). `chunk_wy` alone already gives 1.85×.
- **Maximum throughput (B256):** the best measured row is `loss_only` = `loop` + `chunk` + `ignore_index`, C64:
  355,811 supervised tokens/s, 1.033× baseline at the same shape (spread ≤0.4%), peak 25.8 GiB. `grouped` should not
  be used at this size. **Not measured:** the `loop` + `chunk_wy` + `ignore_index` combination, the likeliest best
  large-batch configuration (each of its parts is ≥1.01× alone). Batches above 256 were not run (sweep grid limit;
  a linear prediction puts B512 at ≈52 GiB) [D].
- Defaults unchanged. A shape-dependent default, or `chunk_wy` + `ignore_index` as the canonical default, is for the
  owner to decide after the unmeasured combination is measured.

## 5. Research continuity (sources in `research/evidence/registry.md` §OPT; nothing implemented)

| source | verified status | mechanism | fit to RINA | limitations recorded | experiment, if ever |
|---|---|---|---|---|---|
| Recycler (ByteDance Seed, PDF 2026-10-25) | no arXiv ID, no venue, no named authors | previous token's top-layer state → `Linear(RMSNorm(·))` (zero-init) → added to the next input embedding | RINA already carries cross-position memory in the GDN state. Recycling `h_{t−1}` into the input makes the temporal scan's input depend nonlinearly on its own outputs, which breaks chunk-parallel training. It needs the paper's multi-pass approximation: **2× training cost**, verbatim | gains are token-efficiency, not compute-matched (+1.87 score at +100.5% compute, Fig. 8); model sizes undisclosed; no seed count; Transformer with KV cache | only as matched-compute A/B (vs a 2×-token baseline), ≥3 seeds; low priority |
| Hierarchical Residuals (arXiv 2610.41711v1) | preprint | D-wide PostNorm outer residual across blocks of d-wide layers, gated read/write projections | blocks would map to RINA's 2 shared-weight loops. Per-loop R/W at D=2d plus embed/head projections ≈ **+786k params (+14.1%)** [D], which changes the 5,575,944 contract; not "amortised" at depth 2. Their HiNorm control (boundary RMSNorm only; +256 params per loop boundary here [D]) alone beat their baseline | smallest model 70M, depth ≥ 8, attention, no seed count; 1.30× FLOP efficiency from one fitted law; 91.7–93.1% throughput | E-HiNorm (norm on the residual between loops) as a cheap matched-param A/B; ≥3 seeds; new architecture version |
| Mixture of Activations (arXiv 2605.26647v3) | preprint; "accepted by NeurIPS 2026" per arXiv comment, unconfirmed | token-adaptive soft mixture of activations on SwiGLU's linear branch (one-MoA), gates `φ(u_kᵀx)` | local to each expert FFN; keeps routing, dispatch and the plastic path. ≈ K·d = 7·256 = 1,792 params per expert, ≈14.3k total (+0.26%) [D]. In RINA's eager regime the K extra elementwise ops per expert per loop add launches; the 1.02× overhead was measured **with torch.compile + Triton**, which RINA does not use | MoE runs tuned the lr for the baseline only; gains ≈0.01 loss; no seed count | E-MoA one-sided, matched params, overhead measured on A100 first; ≥3 seeds |
| Loss of plasticity (Dohare et al., Nature 2024, PMC11338828) | peer-reviewed | continual backprop reinitialises a tiny fraction of low-utility units; L2 and shrink-and-perturb help | relevant to H1/H3 and the plastic path. Verbatim: "Adam, Dropout and normalization actually increased loss of plasticity", and RINA uses AdamW and RMSNorm. No transformer, LM, MoE or recurrent experiments | Methods (utility formula, ρ, maturity) read only as a model summary | once training exists: track dead units, weight norm and effective rank per expert as diagnostics; no mechanism change |

## 6. Next recommended optimization (from the profiler evidence)

1. **Measure before changing code** (cheap, needs its own authorization). Two rows:
   - `loop` + `chunk_wy` + `ignore_index` at B128/B256 (the unmeasured likely-best combination);
   - an interval-union per-operator device-time table at B256 for `loop` vs `grouped`, to locate the grouped
     large-N regression.

   Expected cost is similar to the sweep's measured ≈$0.10.
2. **At B ≥ 128 the bottleneck is device work, not launches** (busy ≥0.91). The next gains are in memory-bound
   non-GEMM kernels: ≈55% of device time is not FP32 FLOPs at peak [D]. Candidates, each exact and each requiring A100
   parity again:
   - fewer full-tensor copies in the residual/norm path;
   - grouped dispatch without one-hot weight selection (index the stacked weights directly) and with lower padding;
   - restricting `grouped` to small N.
3. **Not recommended now:** `torch.compile`. It reorders FP32 reductions, so parity must be re-run, and it would
   introduce a compiler capability the brief excludes without owner approval. Also not recommended: TF32 or BF16
   (excluded / deferred).

## 7. Cost (Modal billing report, read 2026-12-03; may still lag)

| app | A100-80GB | memory | CPU | total |
|---|---|---|---|---|
| `gpu_opt_parity` (ap-WLOmIkr…) | $0.00833 (≈11 s) | $0.00043 | $0.00032 | **$0.00908** |
| `gpu_fp32_sweep` (ap-3HtxNlv…) | $0.09444 (≈126 s) | $0.00484 | $0.00357 | **$0.10285** |
| **cumulative** | | | | **$0.11193** of the $1.00 cap |

One execution each, no retries; both apps stopped.
