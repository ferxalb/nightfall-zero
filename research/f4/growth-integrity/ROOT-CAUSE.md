# F4-00-R — Functional growth integrity: root cause, fix, validation (2026-12-04)

**Status: F4-02 remains BLOCKED.** The fix below is validated locally on the pinned lock (torch 2.15.0, Python 3.11). The canonical
validation is the pinned Modal CPU image (`cpu_test_suite`), and it has **not** been re-run: that needs a new owner-signed authorization.
The drafts in `research/f4/*.draft.json` were regenerated but are unsigned. No Modal job was launched and nothing was spent.

## 1. The failures (evidence preserved, unchanged)

`research/f4/cpu-suite-f4-02-result.md` (commit `3c9a44d`), pinned image: 920 passed / 8 failed / 2 skipped. The two neural failures:

- `tests/unit/test_growth.py::test_grown_experts_are_exactly_inert_until_activated_and_then_train`
- `tests/unit/test_h1.py::test_run_seed_end_to_end_on_fake_data` (`expert_growth.inert_ce_equal` False)

The other six were image-mount failures in `test_f4_02_plan` (§6). The raw remote logs (`research/f4/results/cpu-suite-f4-02*.txt`) are
local to the owner's machine and not in Git (`*.txt` is ignored), so they are not in this checkout. Neither failure is classified as a
false positive: both are real, as shown below.

## 2. Reproduction

On the pinned lock (`uv sync --frozen --extra neural --extra dev --extra tokenizer --extra scale`, image env `OMP_NUM_THREADS=2`,
`PYTHONHASHSEED=0`) on this 4-vCPU Intel Xeon (AVX-512), both tests **pass** natively. `ATEN_CPU_CAPABILITY={default,avx2,avx512}` ×
threads {1,2,4} still pass, as do `DNNL_MAX_CPU_ISA=AVX2`, `MKL_ENABLE_INSTRUCTIONS=AVX2` and `MKL_CBWR=AVX2`. Both **fail** as soon as
MKL is forced off its AVX2/AVX-512 SGEMM kernels:

| environment | the 2 tests |
|---|---|
| native (AVX-512) | pass |
| `MKL_CBWR=COMPATIBLE` | **fail** |
| `MKL_ENABLE_INSTRUCTIONS=SSE4_2` (+ `ATEN_CPU_CAPABILITY=default`) | **fail** |

So the outcome depends on which BLAS kernel runs. **Hypothesis, not verified:** the Modal CPU host's MKL took a different SGEMM path,
for example a non-Intel CPU. The committed evidence does not record the remote CPU model. `checks.env_report()` now records `cpu_model` and
the BLAS environment variables, so the next authorized run settles this.

## 3. First divergent operation

`probe_divergence.py` runs the model's own forward, traced through hooks and wrappers around the dispatch entry points, before and after
`grow_experts(m, 2)`. It compares every intermediate and every gradient with `torch.equal`. Evidence is in `evidence/probe-*.json`
(3 backends × 3 seeds × 3 MKL paths, before and after the fix).

Before the fix, under `MKL_CBWR=COMPATIBLE`, grouped backend, seed 0:

| op (loop 1, then loop 2) | bit-identical | max abs diff |
|---|---|---|
| temporal memory / state, router input `z` | yes | — |
| **router logits** | **no** | 1.19e-7 |
| route weight (max prob), route index, expert update (loop 1) | yes | — |
| router logits (loop 2) | no | 1.19e-7 |
| route weight (loop 2) | no | 5.96e-8 |
| expert update (loop 2) | no | 1.49e-8 |
| final norm → logits | no | 1.2e-7 / 2.2e-8 |

On the `COMPATIBLE` and `SSE4_2` paths, every backend (`loop`, `loop_fused`, `grouped`) and every seed diverges first at the router
logits. On those paths 17–22 pre-existing parameter gradients change. The new experts receive no nonzero gradient. Natively the probe
shows no divergence.

The primitive in isolation, from the probe's `primitives` field, is
`F.linear(z, W[:3])` vs `F.linear(z, cat(W, 0))[:, :3]` with z ∈ R^{24×16}:

- bit-identical natively;
- 9.5e-7 apart under `MKL_CBWR=COMPATIBLE`;
- 1.4e-6 apart under `SSE4_2`.

Exact zeros contribute nothing, but the *output width* N = 3 → 5 changes the kernel's blocking, and with it the summation tree over the
K = width reduction for the old columns.

### A sibling defect of the same class: rank growth

`grow_rank` makes `B' = [B, 0]`, so the plastic GEMM's reduction length becomes 2r. In the fused paths (`loop_fused`, `grouped`) it also
makes the down projection's reduction **K = hidden + r → hidden + 2r**, and that re-associates the *stable* path's sum. The unmodified
code fails `test_grow_rank_preserves_function_exactly_and_trains_on` and `test_h1.py::test_growth_gate_on_grouped_model_with_optimizer_state`
under `MKL_CBWR=COMPATIBLE`. These did not fail on the pinned image, but they are the same defect and are fixed the same way.

### Two further deviations, present even natively

These are measured by `tests/unit/test_growth_integrity.py` on the unmodified code:

1. The balance statistic summed over 5 terms (two exactly zero) instead of 3. It was only `allclose`, which is why the original test
   asserted `allclose` there.
2. The grouped backend stacked the inert experts' weights and gave them zero-tensor gradients instead of the oracle's `None`.

Negative control: the new tests fail on the old `src/` in 60 of 60 bitwise cases under `MKL_CBWR=COMPATIBLE`, and in 21 of 60 natively
(all the expert-growth configurations). They pass 60 of 60 on the new code on every path.

## 4. Root cause, stated mathematically

A float32 GEMM computes ŷ_j = fl_T(Σ_k z_k W_jk), where the summation tree T = T(N, K, ISA, threads) is chosen by the kernel. Growth by
inert components changes the real-valued result by exactly 0, but it changes the shape (N, or K), and so it can change T. Any two trees agree
only within the classical bound |ŷ_T − ŷ_T'| ≤ 2γ_K Σ_k |z_k W_jk|, with γ_K = Ku/(1−Ku) and u = 2⁻²⁴ (Higham, *Accuracy and Stability of
Numerical Algorithms*, §3.1), not bitwise. PyTorch documents exactly this. From the *Numerical accuracy* notes
(https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html, read 2026-12-04):

- "PyTorch is not guaranteed to produce bitwise identical results for floating point computations that are mathematically identical";
- in the "Batched computations or slice computations" section, "(A@B)[0] … is not guaranteed to be bitwise identical to `A[0]@B[0]`" and
  "an operation applied to a tensor slice is not guaranteed to produce results that are identical to the slice" of the full result.

The old growth implementation relied on the opposite assumption: that `z @ [W; 0]ᵀ` restricted to the old columns equals `z @ Wᵀ`. That
held on the AVX-512 path and did not hold on the pinned image's path.

Function preservation in the Net2Net sense (Chen, Goodfellow & Shlens, ICLR 2016, "function-preserving transformations between neural
network specifications") is a statement in real arithmetic. Our contract, logits "bit-identical" after inert growth, is stronger. It holds
only if the floating-point **computation plan** of the ungrown model is executed verbatim.

Why it matters beyond the test: the ulp error enters the router softmax, then the max probability, which scales every expert output.
Near-ties make the argmax itself unstable, so a "neutral" growth can re-route tokens on a large model. It is a discrete divergence, not
noise.

## 5. Fix: inert components are not part of any computed shape

### 5.1 Registered / routable / executable experts (`dispatch.ExpertPlan`, `Foundation.expert_plan`)

- **Registered**: every expert in `model.experts`. Parameters, `state_dict`, checkpoints and `load` columns `[L, E]` are unchanged.
- **Routable**: router offset finite. The router GEMM runs over the routable rows only, through the view `W[:k]` when they are a prefix,
  i.e. the *same* GEMM shape, strides and kernel as the ungrown model. Softmax, argmax and the balance statistic run over k only. Exact
  equivalence in real arithmetic: softmax over the routable set equals the old full-width softmax with `-inf` offsets, since
  exp(−∞) = 0. Probation experts (finite negative offsets) are routable, and they change the function by design.
- **Executable**: routable experts plus the branch children their hard gates can reach (closure over `branch_child`, depth bounded by
  `branch_depth`). Only these are stacked by `grouped` or visited by `loop` / `loop_fused`, so the grouped block bound, block size and
  bmm batch count are those of the ungrown model. An inert expert never enters the graph, and its `grad` stays `None`, as in the oracle.
- **Observability preserved**: `ExpertRouter` (a subclass of `nn.Linear`, same `router.weight`) still returns full-width raw logits
  `[N, E]` to forward hooks (rs01, h1b, h1c, f3_eval, f4_01, f4_02, checks). The non-routable columns come from a second, *detached* GEMM
  that feeds nothing back. An all-routable model calls the router exactly as before, so any `nn.Module` router still works.
- **No host synchronisation per forward**: the plan is cached on the identity and in-place version counter (`_version`) of
  `router_offset` / `branch_child`, plus expert count, branch depth and device. The old code read `int(isfinite(offset).sum())` on the
  host in every loop.

### 5.2 Rank segments (`RinaExpert.rank_segments`)

`grow_rank` records boundaries (r0, r1, …, R). The plastic path is Σ_s B_s A_s z, evaluated segment by segment in order. In the fused
paths, segment 0 stays inside the original fused GEMMs (`[gate; up; A0]`, `[down | B0]`, with K = hidden + r0), and later segments are
added afterwards as separate GEMM pairs. At growth B_s = 0, so each later segment yields exactly ±0, and x + (±0) = x in IEEE-754: the
grown model's logits equal the ungrown model's on any BLAS. `topology` records `rank_segments` only when they differ from the single-growth
default (base, final), so existing topology digests (F4-01 evidence) are unchanged.

## 6. EVIDENCE: exactly the research/f4 files needed, no circular digest

The six image-mount failures came from `test_f4_02_plan` reading `research/f4/**`, which was not in the image. Shipping `research/f4`
wholesale would also ship `cpu-suite-authorization.draft.json` and the signed `authorization-*.json`. Those carry `source_tree_sha256`, the
digest of the tree they would then be part of, a fixed point that cannot be satisfied.

Now `checks.F4_EVIDENCE_FILES` (part of `SOURCE_FILES`, so it is mounted file by file and hashed with the sources) lists exactly 27 files:

- `results/billing.json`;
- the 3 `results/s*/f4-01-result.json`;
- the 21 `results/s*/<arm>/integrity.json`;
- the two drafts the suite checks for currency: `f4-02-authorization.draft.json` and `f4-01-publish-authorization.draft.json`.

The drafts bind only execution-source and manifest digests, never the tree digest. `source_manifest` refuses, fail-closed, any shipped
research JSON that contains `source_tree_sha256`. `tests/unit/test_infra_evidence.py` pins the list to what `f4_02_plan` /
`f4_01_publish_plan` read and checks that the binding graph is acyclic.

The order is therefore: code → F4-02 and F4-01-publish drafts → tree digest → CPU-suite draft (`make_authorizations.py` writes in that order).

## 7. Computational implications (measured on CPU only)

`evidence/bench-cpu.json` reports the median of 15 forward+backward passes of the default-size Foundation, B=4, T=256, 2 threads, in two
interleaved old/new rounds:

| configuration | before | after |
|---|---|---|
| grouped, 8 inert experts | 0.564 / 0.622 s | 0.514 / 0.506 s |
| grouped, ungrown | 0.522 / 0.521 s | 0.515 / 0.512 s |
| loop | 0.22–0.26 s | 0.22–0.26 s (same, within noise) |

With the fix, inert growth adds no measurable cost: grouped with 8 inert experts takes about as long as the ungrown model. These are CPU
timings only and **say nothing about A100 time**.

Costs added by design:

- one detached `N × (E−k) × d` GEMM for hook observability, with no backward;
- one extra GEMM pair per rank-growth event per executed expert in the fused paths. That rank is computed anyway; it is just less fused.
  A later explicit consolidation would restore a single GEMM, at the price of an ulp change, which must be a recorded event, not a side
  effect.

The bitwise guarantee assumes the kernel is deterministic for a fixed shape: true for MKL on CPU at a fixed thread count, and required on
CUDA through `use_deterministic_algorithms(True)`, which F4-02's job sets. It also assumes inert parameters are finite (0 · NaN ≠ 0).

## 8. Validation run here (local, pinned lock; NOT the canonical Modal image)

| full suite, final tree with regenerated drafts | 1001 passed, 1 failed, 4 skipped | 1001 passed, 1 failed, 4 skipped |

- **The 1 failure**: `test_f3eval_plan::test_git_bound_result_never_contains_corpus_derived_text` imports `modal`, which is not
  installed in this local venv (the Modal runtime provides it). It fails identically on `3c9a44d`.
- **The 4 skips**: three need the `modal` package, one needs IPv6. All are environment-only and do not occur in the image.
- **Before regenerating the drafts**: `test_committed_drafts_are_unsigned_and_current` also failed. It is expected to: the bound sources
  changed. It passes after regeneration.
- **Without torch** (system Python 3.13): the new tests run or skip cleanly. The F4 plan, infra and evidence tests: 37 passed, 3 skipped.
- **The growth, branch, topology, foundation, optimized, opt05, f4_01, f4_02, train-step and rs01 tests** (476): all pass under four
  kernel configurations (native, `MKL_CBWR=COMPATIBLE`, `MKL_ENABLE_INSTRUCTIONS=SSE4_2` + `ATEN_CPU_CAPABILITY=default`,
  `MKL_ENABLE_INSTRUCTIONS=AVX2` + `ATEN_CPU_CAPABILITY=avx2`).
- **`tests/unit/test_growth_integrity.py`**: 71 tests covering:
  - the `loop`, `loop_fused`, `grouped` and `grouped`(index, v2) backends;
  - 3 seeds and 5 growth configurations (experts +2; experts +1 +1; rank 4→8; rank 4→6→8; rank + experts);
  - plan semantics and cache invalidation, non-prefix routable sets, and the topology round-trip;
  - a subprocess re-run under `MKL_CBWR=COMPATIBLE` (the failing kernel path), part of the canonical suite.

No original test tolerance was relaxed and no assertion removed. The originally failing tests are unchanged and now pass on every kernel
path tried.

## 9. Gate

F4-02 stays blocked until the pinned Modal CPU suite passes on these sources. That requires the owner to review and sign the regenerated
`research/f4/cpu-suite-authorization.draft.json` (tree digest), then the F4-01 publication draft and the F4-02 draft. Nothing was signed
on the owner's behalf.

## References

- PyTorch documentation, *Numerical accuracy*, https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html (read 2026-12-04; the
  `stable` URL redirects there).
- T. Chen, I. Goodfellow, J. Shlens, *Net2Net: Accelerating Learning via Knowledge Transfer*, ICLR 2016, arXiv:1511.05641 (v4, 2016-04-23).
  Abstract read on arXiv, whose comment says "ICLR 2016 submission". The Google Research publication page lists ICLR 2016 (seen through
  search; the ICLR 2016 archive pages returned 404).
- A. Ibrahim, B. Thérien, K. Gupta, M. L. Richter, Q. Anthony, T. Lesort, E. Belilovsky, I. Rish, *Simple and Scalable Strategies to
  Continually Pre-train Large Language Models*, Transactions on Machine Learning Research (TMLR), June 2024, arXiv:2403.08763 (v4,
  2024-09-04). Authors, title and versions were read from arXiv. The venue and month are the owner's correction: TMLR/OpenReview blocked
  automated reading and arXiv shows no journal reference, so they were not independently verified here.
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM 2002, §3.1 (summation error bound). Standard result,
  cited from the book's well-known statement, not re-read in this session.

## 10. Final validation (F4-00-R-V, 2026-12-04): status per item

Source tree `46fa856fc9b8…` (292 files). Local evidence: `evidence/local-validation-46fa856fc9b8.json`, `evidence/gate-cpu-*.json`,
`evidence/budget-preflight.json`. **Canonical (pinned Modal image) and A100 runs: NOT executed.** No authorization for this tree has been
signed, and this environment has no Modal client or credentials. F4-00-R stays open.

| item | local result (pinned lock, this CPU, native + `MKL_CBWR=COMPATIBLE`) | canonical result |
|---|---|---|
| zero neural failures, zero unjustified infra failures | 1006 passed; 1 failed, environment-only (`modal` not installed, fails identically on `3c9a44d`); 4 skips, environment-only | pending: `cpu_test_suite` |
| bitwise inert growth: logits, recurrent state, balance, load, CE, every gradient | 120/120 gate cases (tiny + canonical 5.58M size; 4 backends × 3 seeds × 5 growths) on both MKL paths; 72 growth-integrity tests | pending: `cpu_test_suite`, then `gpu_growth_integrity` on A100-80GB |
| ExpertPlan cache invalidation | grow, offset edit / reset, branch, device move: all pass. Review found and fixed a crash for growth under `torch.inference_mode` (inference tensors have no version counter; they are now never cached) | same as above |
| rank-segment persistence, historical checkpoints | multi-growth segments round-trip through topology. Fixture **written by the pre-fix code `3c9a44d`**: ungrown checkpoint reproduces logits and state **bitwise**; grown (rank, inert experts, branch) rebuilds with the **same topology digest**, loads strictly, routes every token identically, logits within 8.9e-8 (old code evaluated the shape-changed plan) | in suite |
| no circular digests | `source_manifest` refuses any shipped JSON binding `source_tree_sha256`; the four drafts: the two tree-binding ones (CPU suite, A100 gate) are outside the tree; the F4-02 and publication drafts are inside it and bind no tree digest | in suite |
| remote CPU and BLAS identification | `neural_suite` and the A100 gate now return `cpu_model`, BLAS env, torch CPU capability and `torch.__config__` | pending |
| versioned JSON evidence | `run_job` writes `research/f4/results/<job>-<tree12>-<UTC>.json` (exclusive create, pass or fail) | written by the runs |

### A100 functional-preservation gate (new, registered, not launched)

Job `gpu_growth_integrity` (plan `e16023ea…`) runs `infra.modal.growth_gate.run("cuda")`:

- one A100-80GB, deterministic algorithms, TF32 off;
- random-init models and test tensors only, no optimizer, nothing written;
- 600 s timeout, no retries; expected USD 0.19, worst case 0.49;
- any non-identical output, state or gradient, or any plan/segment check failing, raises and stops the job.

The CPU suite runs the same code, so the CPU suite exercises the A100 job's logic. It does not modify F4-02, its criteria or its registered limits.

### Budget (projection, `evidence/budget-preflight.json`)

| item | USD |
|---|---|
| billed (`billing.json`) | 2.2992 |
| pending CPU suite, worst | 0.040 |
| pending A100 gate, worst | 0.485 |
| pending publication, worst | 0.063 |
| F4-02, worst | 3.425 |
| delayed-billing margin | 0.20 |
| **projected cumulative** | **6.51** |
| F4-02 registered cumulative limit | 6.00 |

Even at the expected cost of the pending jobs, the projection is 6.15. **After these validation runs, F4-02's worst case no longer
fits the owner-registered cumulative limit.** This is a decision for the owner: raise the limit or reduce F4-02. It is not changed here.
Recompute from real billing after the publication, as instructed.

**Owner decision (2026-12-04, turn after c91d131):** cumulative limit proposed at USD 7.00, F4-02 individual limit kept at
USD 3.50. Applied to `infra/modal/f4_02_plan.py::CUMULATIVE_LIMIT_USD` (the binding is exact, so the F4-02 draft was regenerated);
the draft's `prior_spend_usd_with_margin` is now 3.10 (billed 2.2992 + pending worst 0.588 + margin 0.20, rounded up).
Projected cumulative worst 6.51 <= 7.00. No scientific criterion, arm, seed or threshold changed (thresholds digest unchanged).

### Order to run (owner)

1. Review and sign `research/f4/cpu-suite-authorization.draft.json`, then run
   `modal run -m infra.modal.app::run_job --job cpu_test_suite --authorization <signed>`.
2. If it passes with zero neural failures, sign `f4-01-publish-authorization.draft.json` and publish the 21 checkpoints
   (`infra/modal/f4_01_publish.py`, its own authorization).
3. Sign `gpu-growth-integrity-authorization.draft.json`, then run
   `modal run -m infra.modal.app::run_job --job gpu_growth_integrity --authorization <signed>`. Stop on any regression.
4. Recompute the cumulative budget from billing; resolve the cumulative-limit gap; only then sign `f4-02-authorization.draft.json`.
