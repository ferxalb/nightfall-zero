# Foundation F1 optimization milestone (OPT-01..04) — 2026-12-02

Status (updated 2026-12-03): **A100 parity PASSED and throughput measured — see `acceptance.md`.** Original status: implemented behind reversible flags; locally verified on an exploratory runtime only; A100 parity and
throughput NOT measured. Defaults are unchanged (oracle backends). No architecture, parameter, objective or
precision change. Nothing paid was launched.

Evidence labels: **[M]** measured this session (state where), **[D]** derived analytically, **[V]** read in a primary
source this session, **[A]** archived evidence in the repo, **[U]** unverified / assumption.

## 0. Baseline and repository state (verified, not assumed)

- Base commit `d660152` (main). Working tree before this work: one unrelated user edit (`README.md`), left untouched.
- Canonical F1 re-checked [M]: 5,575,944 parameters (asserted for every backend combination); width 256, vocab
  8192, 4 heads × 64, 2 interleaved loops with independent states, 8 top-1 dropless SwiGLU experts, rank-16 plastic
  path, no attention/KV cache (`src/rina/architecture/`).
- A100 baseline [A] (`research/foundation/gpu/gpu_fp32_profile.json`, commit `7eee7cd`): B=16,T=512 fwd+bwd
  56.9 ms = **144,053 tokens/s**; inference **561,995 tokens/s**; peak **1,759,777,280 B = 1.64 GiB**; recorded
  `device_busy_fraction` **0.54** at B=8. Optimizer excluded. Throughput counts all B·T tokens, not supervised ones.
- **Correction to that record [D]:** `_operator_table` sums `self_device_time_total` over *all* `key_averages()` rows.
  That table contains both aten ops and the kernel rows they launch (e.g. `aten::copy_` 7.19 ms *and*
  `direct_copy_kernel` 5.19 ms; `aten::mm` 23.7 ms *and* the `ampere_sgemm_*` rows), so kernel time is counted
  twice. The recorded 0.54 is therefore most likely ≈2× too high (≈0.27 busy): the baseline is *more* launch/host
  bound than recorded. Not re-measured; the new sweep counts device-type events only.
- Stale docs found: `architecture.md` header/§7 still say "specified, not yet implemented / steps 5–6 not run";
  `validation-plan.md` §8–§12 supersede them (F1 closed). Pointers added; history kept.

## 1. What was implemented (all opt-in)

| flag (FoundationConfig / call) | values (default first) | what |
|---|---|---|
| `expert_backend` | `loop` (oracle), `grouped` | OPT-02 sync-free block-padded dispatch + OPT-03 fused projections (`dispatch.py`) |
| `temporal_backend` | `chunk` (default), `reference` (oracle), `chunk_wy` | OPT-04 batched WY/UT chunk form (`temporal.py::_chunked_wy`) |
| `foundation_loss(impl=…)` | `reference`, `ignore_index` | OPT-04 exact loss path without the shifted-logits copy |
| `Foundation.release_unrouted_expert_grads(activity)` + `ExpertActivity` | — | restores oracle `grad=None` for experts that received no valid token in the whole optimizer step (accumulated over microbatches and loops; fixed 2026-12-02, see `acceptance.md` §0) |

Files: `src/rina/architecture/{dispatch.py (new), foundation.py, temporal.py, config.py}`,
`configs/models/foundation.yaml`, `infra/modal/{checks.py, jobs.py, app.py}`,
`tests/unit/{test_optimized.py (new), test_temporal.py, test_foundation.py, test_gpu_checks.py, test_infra_jobs.py}`,
`research/foundation/opt/cpu_op_counts_exploratory.json` (new), this file, registry/architecture/validation-plan/hypotheses pointers.

## 2. Mathematical equivalence and preserved invariants

**OPT-02 grouped dispatch.** Router, softmax, `argmax`, selected probability `w` are the *same code* as the oracle;
only "run expert `i` on its rows" changes. Token *i* routed to *e_i* gets slot `start[e_i] + rank_i`, `rank` from
the cumulative sum of the one-hot (stable order, no sort), `start` the exclusive cumulative sum of counts rounded up
to the block size *M*. Each block holds rows of one expert; block count ≤ ⌈N/M⌉+E is a static function of N, so
there is **no `nonzero`/`item`/`bincount`/`one_hot`** — no host synchronisation [M: aten-op log, forward and
backward]. Empty slots read an appended zero row; empty experts own no block; collapsed routing uses ⌈N/M⌉ blocks
(dropless for any routing). Each block's weights are selected by a one-hot matmul (an exact copy in FP32 since
1·w+0·… = w for finite weights; its backward is a deterministic matmul, not an atomic scatter-add). Output =
`gather(slot) · w`, then `where(valid, ·, 0)`: padding contributes exactly zero to output and to every gradient (R4).
`M = clamp(pow2(⌈N/(8E)⌉), 16, 4096)` ⇒ ≤ 9E = 72 blocks and padding waste ≤ E(M−1) rows (≤12.4% at N=8192).

**OPT-03 fused projections (exact in real arithmetic).** `[g;u;a] = [W_gate;W_up;A]z`,
`F(z) = [W_down | B][SiLU(g)⊙u ; a] = W_down(SiLU(W_gate z)⊙W_up z) + B A z`. Five projections → two batched
matmuls. Concatenated weights are built **once per forward call** from the live per-expert parameters and shared by
both loops (≈8.5 MB copies); parameters, names, state_dict keys, checkpoints and per-parameter gradients stay per
expert, stable vs plastic separately (future selective optimizer updates unaffected). Only FP32 summation order
differs from the oracle.

**Empty-expert optimizer semantics.** The oracle never puts an unrouted expert in the graph ⇒ `grad is None` ⇒ AdamW
skips it. The grouped path yields exact zeros, and AdamW would then still apply stale moments and weight decay.
`release_unrouted_expert_grads(activity)` restores `None` (one host read per step, outside the dispatch; with gradient accumulation `activity` MUST cover every microbatch — **corrected 2026-12-02**, the original single-`load` form dropped real gradients under accumulation). **Any
future trainer using `grouped` must call it**; tests assert identical None-sets vs the oracle.

**OPT-04 temporal, WY/UT form [V: Yang et al. 2412.06464 Eqs. 6–9 + gated variant].** In the existing chunk algebra
the solve is linear in the incoming state: `E = L⁻¹B(V − P(K sᵀ)) = U − W sᵀ`, `U = L⁻¹(BV)`, `W = L⁻¹(BPK)`. `U`, `W`,
the intra-chunk output operator and decayed keys are computed for **all chunks in one batched pass** (one triangular
solve); only `s_{c+1} = P_last s_c + E_cᵀ(K D_last)` stays sequential (2 matmuls/chunk); outputs are one batched
matmul after the loop. Products `D = ∏α`, never ratios (resets/zero gates safe). Tail chunks are padded with identity
tokens (α=1, β=0, q=k=v=0) and cut — exact R4 identity, so T need not divide the chunk.

**OPT-04 loss.** `ignore_index` shifts the *targets* instead of slicing the logits; unsupervised positions (R5 mask
false, last position) get `ignore_index`; `sum/count`. Same full-vocabulary softmax, same objective, same gradients;
no `[B,T−1,V]` copy and no mask product. `count = 0` ⇒ CE exactly 0 (tested).

**Not adopted (with reasons).** *Cut Cross-Entropy* [V, 2411.09009]: needs the model to stop returning logits (I/O
contract §2), a custom Triton kernel (external kernel, not approved), and its backward skips blocks below
ε=2⁻¹² — **approximate gradient filtering, excluded by the brief**; memory is not binding here (logits at
B=256,T=512 = 4.3 GB FP32 of 80 GB) [D]. *FlashQLA* [V, 2611.32039]: SM90/SM100/SM12x only (no SM80/A100), BF16
experiments, TileLang dependency, and its decay-window truncation is approximate — comparator at most, after owner
approval. *torch._grouped_mm* / external grouped-GEMM: not verifiable on the locked runtime from here; avoided.

## 3. Tests and results (actually run)

Runtimes: (a) **exploratory, non-conforming** torch 2.2.2 CPU + scratch `nn.RMSNorm` shim (as in validation-plan §1);
(b) repo `.venv` (no torch, with `modal` 1.6.4) for data/infra tests. **Not run: Linux torch 2.15, A100.**

| command | result |
|---|---|
| (a) neural + infra modules (`tests` minus 3 pyarrow-importing data modules, which conflict with numpy<2 in the scratch env) | **372 passed, 3 skipped** (2 need `modal`, 1 platform loopback alias) |
| (a) `RINA_REQUIRE_TORCH=1 pytest tests/unit/test_optimized.py` | 69 passed |
| (b) `pytest -q --ignore=tests/unit/test_cell.py` | **220 passed, 5 skipped** (torch modules) |
| (b) `pytest tests/unit/test_infra_jobs.py` (modal present) | 15 passed |
| `ruff check .` / `ruff format --check .` | clean / 99 files formatted |
| mutation check, (a), 11 temporary edits restored byte-identical | caught: router-grad detached (50 fail), padding unmasked (16), slot permutation (36), block→expert map (54), plastic path dropped (59), WY decay dropped (37), WY inter-chunk state dropped (38), WY tail α=0 (31), unrouted grads kept (6), loss mask ignored (7). Survived: tail-pad β=1 — an *equivalent* mutant (padded k=0 ⇒ write and erase are 0 for any β). |

Coverage (`test_optimized.py`, plus every invariant test in `test_foundation.py`/`test_temporal.py` now also
parametrised over the optimized backends): dispatch FP64 values + gradients of z, router weight and all 20 expert (4 experts × 5)
parameters at 1e-12 over random / collapsed / empty-experts / last-only routing × padding × N∈{1,5,37,64,100} ×
block sizes; FP32 at 2e-4; full model (interleaved and single) logits, every-loop state, balance, identical load,
CE, all parameter gradients (5e-4, as the existing backend-parity test) and identical None-sets; streaming with
irregular splits; resets on/next to chunk boundaries and on padded tokens; T not a multiple of chunk; batch
isolation; causality; dense-expert oracle; zero-init B ⇒ `∂L/∂A = 0` exactly; state_dict keys/shapes and
5,575,944 parameters identical across all 6 backend combinations; no host-synchronising aten op in grouped
dispatch or the whole optimized fwd+bwd. Tolerances inherited (FP32 2e-4, model grads 5e-4/1e-3); none relaxed.

## 4. Performance: measured vs estimated

**Measured [M], exploratory CPU (not a GPU result)** — `opt/cpu_op_counts_exploratory.json`, canonical config,
B=16, T=512, one fwd+bwd step, aten ops dispatched (device-independent proxy for kernel launches):

| variant (chunk 64) | aten ops / step | host-sync ops / step |
|---|---|---|
| baseline (loop + chunk + reference loss) | 25,836 | 20 (16 `nonzero`, 4 `_local_scalar_dense` from `one_hot`) |
| grouped only | 24,958 | 0 |
| chunk_wy only | 5,890 | 20 |
| **optimized (grouped + chunk_wy + ignore_index)** | **5,006 (−81%)** | **0** |

Chunk 32/128: baseline 29,436/24,036; optimized 4,926/6,966. CPU wall time is **not** improved (optimized ≈2.18 s
vs 1.77 s, single runs; CPU is compute-bound and grouped adds padding/selection work) — irrelevant to the
launch-bound A100 regime but recorded so nobody reads the op counts as a speedup.

**Estimated [D] (assumptions explicit; not results):**
- Baseline B=16 step 56.9 ms / 25,836 ops ≈ 2.2 µs per aten op, i.e. the step time is consistent with being
  host-issue bound. With 5,006 ops the host floor would be ≈11 ms if the per-op cost held [U].
- Device floor: 21.4 MFLOP/token (architecture §6, 6×MAC) × 8,192 tokens = 175 GFLOP per step; at the A100 FP32
  non-tensor peak 19.5 TFLOPS [U: vendor datasheet figure, not re-read this session] ≥ 9 ms at 100% efficiency.
- **Ceiling:** 19.5e12 / 21.4e6 ≈ **0.91 M tokens/s at 100% of FP32 peak (TF32 off)**. The exploratory 700k
  supervised tokens/s would need ≈77% of peak on supervised tokens alone (more on all tokens, since the fixture
  supervises < B·T): **probably not reachable in FP32 without TF32, whatever the launch overhead.** Optimizing
  time-to-quality therefore matters more than chasing it. Only the sweep (§5) can say where the optimized path lands.
- Grouped path costs: weight selection ≈115.6 MB per loop forward (W1 76.7 MB + W2 38.9 MB, ≤72 blocks — constant
  in N), padding waste ≤12.4% of expert rows (expert MACs are 22.5% of the total ⇒ ≤2.8% extra FLOPs).

## 5. A100 plan (prepared, NOT launched) — see `validation-plan.md` §13 for the exact authorization text

1. `gpu_opt_parity` (plan `44e8800f…022d`; expected $0.073, worst $0.243): `checks.optimized_parity` — chunk_wy vs
   FP64 oracle at B=8,H=4,T=512,Dh=64, chunks 32/64/128; optimized model vs full oracle and vs the baseline chunk
   model (logits/state/balance 2e-4, gradients rel-L2 1e-3, same parameter set); invariants; grouped dispatch at
   N=8192 under `torch.cuda.set_sync_debug_mode("error")`. Raises on any violation.
2. Only if 1 passes: `gpu_fp32_sweep` (plan `75e5b10c…a4ac`; expected $0.388, worst $0.728): `checks.fp32_sweep` —
   batch 8…256 ascending for baseline and optimized (skip when the linearly predicted peak > 60 GiB, stop on OOM),
   chunk 32/64/128 at B=16 and each variant's best batch, single-backend ablations; per row: fwd/bwd/fwd+bwd/inference
   medians, cold first step separately (no compilation anywhere), tokens/s and **supervised** tokens/s, peak memory,
   aten ops and host-sync ops per step, CUDA-reported sync events (`set_sync_debug_mode("warn")`), device events,
   device-busy time vs wall (no double counting). 420 s internal budget; skipped configs are recorded with a reason.

## 6. Research findings (verified this session; see `research/evidence/registry.md` §OPT)

| source | status | applicability to RINA | expected cost | failure modes | experiment needed |
|---|---|---|---|---|---|
| Gated DeltaNet (2412.06464) | preprint v3 (ICLR 2025 per prior registry entry, unconfirmed here) | **adopted**: WY/UT form = `chunk_wy`, exact | fewer launches; same FLOPs | none beyond rounding | A100 parity + sweep (§5) |
| Cut Cross-Entropy (2411.09009) | preprint (venue not on page read) | **not adopted** (approximate backward filter; API; kernel) | — | — | none for F1; revisit only if logits memory binds |
| torch.nonzero docs (2.15) | primary doc | confirms "causes host-device synchronization" on CUDA → removed from optimized path | — | — | sync-debug "error" check in §5.1 |
| Dohare et al. Nature 2024 | peer-reviewed | **body still unread** (login redirect again); no claim made | — | — | read before any plasticity design |
| MoLT, ByteDance Seed (2611.34923) | preprint v1 | cross-loop memory reuse; but it is **KV/softmax-attention** based (RINA has no KV cache) ⇒ not transferable as is. 1.7× CE token efficiency at 700M/400B **costs 2.01× FLOPs, 1.99× wall-clock, 1.34× memory** (its Table 11); authors: equal-compute comparison needs a dedicated run | 2× per-token compute | token-efficiency ≠ time-to-quality | analogue: let loop 2 read loop-1 *state* (not KV); matched-compute A/B, ≥3 seeds |
| "Recycler", "Hierarchical Residuals", "Mixture of Activations" | **not found** | MoLT full text (35 pp.) contains none of these terms; web searches found no ByteDance Seed source with these names | — | — | owner to supply exact citations |
| MixerLoop (2608.18230) | preprint v2 | loop only the GDN mixer, FFN once: RINA loops both (D1). 15M: beats FullLoop; 110M: retains ~41.5% of FullLoop's gain; FLOP saving 45.9% is **analytic**; 1.11–1.52× prefill **measured** on RTX 3090 Ti, BF16; single seed | −expert MACs in loop 2 (≈−11% of total MACs [D]) | quality loss at larger scale (their 110M) | `temporal_schedule`-like flag "experts once" vs canonical; matched tokens and matched compute, ≥3 seeds (T1-style) |
| Integral DeltaNet (2611.32063) | preprint v1 | slow integral state `X_t = S_t Diag(λ) + X_{t-1}Diag(1−λ)` + gated readout; fits RINA's per-head state and its WY chunk form (reweighted P/H operators) | +1 state per head per loop (+128 KiB/seq), low-rank gate projections (changes param count) | decode slower (4.63 vs 3.34 ms at 4K, KDA, their Table 5, from summary); WikiText ppl mixed | future extension E-I only; recall fixture + LM pilot, matched params |
| FlashQLA (2611.32039) | preprint v1, MIT code | not usable: SM90+ only, BF16, TileLang, approximate truncation | — | — | none (comparator only, with approval) |
| Anthropic neuron-basis posts (alignment.anthropic.com, 2026-11-23) | blog, not peer-reviewed | SwiGLU neuron readouts via output vectors; evidence on 8–32B dense models only; RINA experts are SwiGLU ⇒ the method *could* be applied to expert neurons — untested at 5.6M / MoE | analysis only | small models may not have readable neurons | post-training interpretability probe once a checkpoint exists |

**Continuity with H1–H3 and growth contract.** None of the above changes F1. Candidate extensions are recorded as
future experiments (hypotheses.md pointer): E-MixerLoop (compute allocation across loops; relates to D1/T1),
E-Integral (slow memory timescale; relates to H1/H3 only if a plastic/consolidation schedule exists), E-LoopMemory
(loop-2 reads loop-1 state; MoLT analogue). Each requires owner approval, a pre-registered protocol, matched
compute and ≥3 paired seeds, and must respect the growth invariants in `f1/CONTRACT.md §2`.

## 7. Open items / exact next authorization

- **Required to measure anything on GPU:** owner approval of `gpu_opt_parity` (then, separately or jointly,
  `gpu_fp32_sweep`) bound to the plan digests above and the source-tree digest recorded in validation-plan §13.
- Linux torch 2.15 CPU suite on this tree (`cpu_test_suite`, existing plan) has not been run.
- Defaults stay `loop`/`chunk`/`reference` until A100 parity passes; switching the default is a separate decision.
