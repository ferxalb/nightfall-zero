# RINA Genesis — Canonical Architecture Specification (F1)

Status: **canonical design, 2026-11-30.** *(Update 2026-12-02: implemented and validated — Linux CPU suite and A100 FP32 parity/profile, F1 closed; see `foundation/validation-plan.md` §8–§12. Optional optimized backends: `foundation/optimization.md`. The "specified / not run" wording below is kept as history.)* Where this file disagrees with any other document
(v0.3 spec, F0 specification, F1 `CONTRACT.md`/`REPORT.md`, configs, roadmap), **this file wins**; §9 lists every disagreement found and its resolution.
No performance, continual-learning or novelty claim is made or supported. No training, no paid infrastructure, no data was touched.

Evidence labels used below: **[V]** verified this session by me against a primary source or by running code · **[A]** archived evidence in
`research/foundation/f1/` (SHA-256 verified this session; probes **not re-run** — no torch runtime on this machine) · **[D]** derived analytically
(`research/foundation/accounting.py`, pure Python, run) · **[U]** unverified / assumption.

## 1. What RINA Genesis is

A small **causal language model** (5,575,944 parameters at the default size [D, matches the instantiated model in `f1/faithful_results.json` [A]]) built from three parts, applied
for a fixed **two loops** of shared weights:

1. **Explicit recurrent token mixer** — a gated delta-rule associative memory, one 64×64 FP32 matrix state per head (4 heads) *per loop*, owned by the caller, never hidden in the module, reset at document boundaries.
2. **Sparse feed-forward** — 8 SwiGLU experts, top-1 per token per loop, dropless; the selected router probability scales the output (gradient path to the router).
3. **Plastic residual path** — a rank-16 linear path `B·A·z` inside every expert, `B` zero-initialised. *In F1 it is only a parameterisation trained jointly with everything else.*

Everything is tied together by an RMSNorm residual stream, tied input/output embeddings (vocab 8192), and a loop-index embedding.

**What it is not (F1):** not trained, not benchmarked, not self-modifying, no growth, no halting, no attention, no KV cache, no memory beyond the per-sequence state, no consolidation.

### Differentiation from conventional architectures (design properties only — none is a performance claim)

| Reference | Same | Different in RINA Genesis |
| --- | --- | --- |
| Transformer decoder | causal next-token LM, residual stream, SwiGLU | no attention/KV cache: cross-token information lives only in a fixed-size state (131,072 B/sequence interleaved [D]); exact recall is capacity-limited (fixture: 128 random associations in a 64-d head → 54% top-1 [A, E2], not a bound for trained models) |
| Gated DeltaNet (Yang et al., ICLR 2025) | **identical state update**, Eq. 10 `S_t = S_{t-1}(α_t(I−β_t k_t kᵀ_t)) + β_t v_t kᵀ_t`, L2-normalised q/k, chunkwise WY-style parallel form [V, body text read] | GDN stacks *distinct* token-mixer+MLP layers and adds short convolution, output gate and output norm; RINA reuses one mixer + one expert bank across 2 loops and (F1) omits conv/gate (decision D3) |
| Switch Transformer (Fedus et al., JMLR 2022) | top-1 routing, FP32 router, balance loss `α·N·Σ f_i P_i` with α=10⁻² [V, body text read] | dropless (no capacity factor/token dropping); the same router/experts are applied in both loops |
| Mixture-of-Recursions (Bae et al. 2025) / Universal Transformer | weight sharing across recursion depth; full token mixing at **every** recursion [V, §2.1 read] | RINA fixes depth at 2 (no router over depth, no halting); MoR's token-choice router chooses *recursion depth*, RINA's chooses *expert* |
| LoRA (Hu et al. 2021) | low-rank `B·A`, `B=0` init (A random/B zero is the better of the two inits, Hayou et al. 2024 [V, abstract]) | LoRA freezes the base model; RINA F1 does not freeze anything → the path is ordinary extra capacity until a separate schedule exists |

Honest summary: **every component is prior art.** The only RINA-specific content is the exact composition, its strict state/reset/mask contract, and (deferred) the plasticity/growth hypotheses. Whether the composition beats a parameter- and compute-matched small Transformer is unknown.

## 2. Notation and I/O contract

`B` batch, `T` time, `d=256`, `H=4` heads, `Dh=d/H=64`, `E=8` experts, `hidden=512`, `r=16`, `L=2` loops, `V=8192`.

Inputs: `ids [B,T] int`; `valid [B,T] bool` (default all true); `reset [B,T] bool` (token starts a document; default false); `state [B,L,H,Dh,Dh] fp32` (default zeros).
Outputs: `logits [B,T,V]`, `state` (same shape), `balance [] fp32`, `load [L,E] fp32`.

Rules (each is a test in §7):

- **R1 Causality.** Output at `t` depends only on `ids[≤t]`, `valid[≤t]`, `reset[≤t]`, `state`. No routing/halting decision may use other tokens (no expert-choice, no global top-k, no capacity ranking across time).
- **R2 Sequence isolation.** Sequence `b` is independent of every other sequence in the batch (forward value and, except through the shared loss mean, gradients).
- **R3 Reset.** `reset[j]` zeroes every loop's state *before* the write of token `j` (effective `α_j := 0`; the write still happens).
- **R4 Padding is identity.** Where `valid=false`: `α:=1, β:=0` (state unchanged, nothing written); `reset` is ignored; outputs at that position are unspecified; the position contributes to **no** loss, load or balance statistic. Consequence: padded and unpadded batches give identical valid-position outputs and identical returned state.
- **R5 Targets.** Next-token target for position `t` is `ids[t+1]`, supervised iff `valid[t] ∧ valid[t+1] ∧ ¬reset[t+1]`. (Reset alone does *not* mask the cross-document target; this mask does. F0 lacked it.)
- **R6 State carry.** `state` returned by one call, fed to the next with the continuation tokens, reproduces the single-call result (streaming parity). Gradients flow through carried state; detaching is the caller's declared choice. F1 packs sequences with zero initial state and carries nothing.
- **R7 Fixed compute.** Loops = 2, top-1 experts, no parameter growth: per-token FLOPs are independent of the input.

## 3. Forward computation (canonical)

```
h ← Embedding[ids]                                              # N(0, 0.02²) init, tied with the head
for ℓ in 0 .. L-1:
    # (a) temporal mixing — shared weights, separate state S[:,ℓ]
    u        = RMSNorm_t(h)
    q,k,v    = split(W_qkv u)  reshaped [B,H,T,Dh];  q,k ← L2norm(q,k; eps=1e-6)   [fp32]
    α,β      = sigmoid(W_g u + b_g)  per head                                          [fp32]
    α ← 1, β ← 0 where ¬valid ;  α ← 0 where reset ∧ valid
    S_j      = α_j S_{j-1} − β_j (α_j S_{j-1} k_j) k_jᵀ + β_j v_j k_jᵀ ;   y_j = S_j q_j     [S: Dv×Dk, fp32]
    h        ← h + W_o concat_heads(y)
    # (b) sparse expert — shared weights
    z        = RMSNorm_l(h + depth[ℓ])
    p        = softmax_fp32(W_r z) ;  i = argmax p ;  w = p_i
    F_i(z)   = W_down( SiLU(W_gate z) ⊙ W_up z ) + B_i A_i z
    h        ← h + w·F_i(z) / L
logits = RMSNorm_f(h) · Embeddingᵀ
```

Only the selected expert runs for each token (no capacity drops). Invalid rows may be skipped; their outputs are unspecified (R4).

**`temporal_schedule`.** `interleaved` (canonical, above) runs (a) in every loop with `L` independent states. `single` runs (a) only at ℓ=0 with one state (this is F0; state `[B,1,…]`). Never reuse the final state of a full pass as the initial state of another pass over the same sequence (future leak); each depth streams its own state.

**Why interleaved is canonical (decision D1, provisional).** In `single`, the memory sees only embeddings and expert output can never influence it: measured gradient of the last-token loss w.r.t. the loop-0 activations at earlier positions is exactly 0 for 3/3 seeds, versus 0.043/0.044/0.054 interleaved [A, `faithful_results.json`]. Every cited reference mixes tokens at every depth/layer (GDN block = mixer + MLP per layer; MoR/UT apply attention at every recursion [V]). Cost of `interleaved` vs `single`: +10.2% forward MACs, 2× state [D]. This is a structural argument, **not** quality evidence; the matched A/B comparison in the F0 protocol decides, and `single` stays as the control (config flag, zero extra code beyond a loop condition).

**Loss.** `CE(next-token, mask R5)` (token mean) `+ c · mean_ℓ balance_ℓ`, `c = 0.01` (Switch's α [V]; not tuned for this model). `balance_ℓ = E·Σ_i f_i P_i` with `f_i` = fraction of **valid** tokens routed to expert `i` and `P_i` = mean router probability over **valid** tokens. It is a training auxiliary, never a forward dependency.

**Plastic path (F1 scope).** `B_i` zero-init, `A_i` default init, single optimizer, no scaling factor (LoRA's `α/r` is absent; with Adam this changes effective step size — [U]). Consequence at init: `∂L/∂A_i = 0` until `B_i` moves [A, E6]. It is a *linear* path parallel to a *nonlinear* SwiGLU, so it cannot generally be folded into the stable branch [A, CONTRACT §2]. Any continual-learning claim requires a separate update schedule and the baselines of v0.3 §5; none exists.

## 4. Operator backends (one semantics, two implementations)

| backend | role | status |
| --- | --- | --- |
| `reference` | sequential Python loop; numerical oracle; always available | exists (F0 `TemporalCore`, `f1_reference.seq`) |
| `chunk` (default) | block-parallel via unit-lower-triangular solve; pure PyTorch, in-repo | prototype [A] (`f1_reference.block`): output/state/grad max error ≤ 2.0e-6 vs oracle over 15 FP32 cases incl. resets and saturated gates; FP64 asserted at 1e-9. **Not yet in `src/`.** |

Optimized backends (2026-12-02, opt-in, same semantics; `foundation/optimization.md`): `temporal_backend: chunk_wy` (all state-independent chunk terms batched, WY/UT form, exact); `expert_backend: grouped` (sync-free block-padded dispatch with fused `[gate;up;A]` / `[down|B]` projections, exact; parameters stay per expert) vs the `loop` oracle (default); `foundation_loss(impl="ignore_index")` (exact, no logits copy). A trainer using `grouped` must call `release_unrouted_expert_grads(activity)` with an `ExpertActivity` accumulated over every microbatch and loop of the optimizer step (`model.expert_activity()`, `.add(load)`), so unrouted experts keep the oracle's `grad=None` (fix of 2026-12-02; the single-`load` form is valid only for one forward call per step). **A100 FP32 parity passed (2026-12-03); throughput sweep in `foundation/acceptance.md`; defaults unchanged.**

`chunk_size` (default 64) has **no semantic effect**; it is a performance parameter. Reset at chunk boundaries and irregular tail chunks must be tested. Block algebra uses products `D_ji=∏α` directly, never ratios (zero gates / resets break ratios) [A]. For normalised keys and gates in [0,1] the state Jacobian `α(I−β kkᵀ)` is non-expansive; this does **not** bound end-to-end gradients or prove long-range memory [A].
Third-party CUDA/Triton kernels (e.g. `flash-linear-attention`, `triton`, `liger-kernel`, `cut-cross-entropy`, TorchInductor/CUDA Graphs, and `grouped_mm`) are owner-authorized (2026-12-05) for integration subject to license compatibility, exact preservation of R1–R7 semantics, and numerical/training-quality parity validation against FP32.

## 5. Initialisation (decision D2, provisional) and precision

- Tied embedding `N(0, 0.02²)`. Reason, measured by me with an embedding-only diagnostic (random fixtures, numpy, not a corpus): with the F0 default `N(0,1)` the loss at the embedding-only residual stream is **255.05 vs ln V = 9.011**; with σ=0.02 it is **9.07** [V]. (Full-model init loss not measured — no torch.)
- Gate projection weights zero; α-bias = logit(2^(−1/h_i)) with per-head half-lives geometric 8→512 (`8·64^{i/3}` = 8, 32, 128, 512 for H=4); β-bias 0 (β=0.5). F0's default gives α≈0.5 at init, i.e. a ≈1-token half-life; on the independent-key fixture the first association's alignment after 128 writes is 0.0015 at half-life 8 and 0.121 at half-life 512 [A, E3] — a toy, not evidence for language. The F0-default init remains selectable (`gate_init: default`) as the control arm.
- All other weights: PyTorch defaults; RMSNorm scale 1; `depth` 0; plastic `B` 0.
- **FP32 always:** q/k normalisation, α/β, state and recurrence accumulation, router logits/softmax, balance statistics, cross-entropy reduction, and master weights/AdamW optimizer states. Other GEMMs and activations (e.g., QKV/output projections, SwiGLU/plastic expert GEMMs, and optionally the tied head GEMM if parity holds) may run under selective BF16 on A100-80GB after passing both step-0 numerical tolerances (`research/foundation/bf16_thresholds.json`) and multi-step real-data training-quality parity against FP32 [A, CONTRACT §3]. FP32 operator parity threshold: atol=rtol=2e-4.

## 6. Feasibility (analytic [D]; nothing measured)

| quantity | `single` (F0) | `interleaved` (canonical) |
| --- | --- | --- |
| parameters | 5,575,944 (embedding 37.6%, experts 57.6%, temporal 4.7%) | same |
| forward MAC/token | 3,233,792 | 3,563,520 (+10.2%) |
| of which tied logits | 64.9% | 58.9% |
| active expert MACs/token | 802,816 (24.8%) | 802,816 (22.5%) |
| training FLOP/token (≈6×MAC) | 19.4 M | 21.4 M |
| temporal state/sequence (FP32) | 64 KiB | 128 KiB |

Reading: at this size the 8192-way head, not the experts, dominates compute, so "sparse" saves little (only 0.8 M of 3.6 M MACs are expert MACs) and matched-FLOP baselines must count the head. A 30 M-token pilot is ≈6×10¹⁴ training FLOPs — negligible against any GPU's peak, so wall-clock will be set by Python/kernel overhead and the sequential state recurrence, **which is why measured profiling (not these counts) gates any cost claim**. Optimizer state ≈ 90 MB (FP32 params+Adam moments) [D]. The local Intel-macOS machine cannot run torch ≥2.5; the canonical runtime is Linux (Modal, `uv.lock`) and is **not yet verified** (environment.md).

## 7. Minimum implementation to integrate the core (ordered; each step independently reviewable)

**Status 2026-11-30: steps 1–4 implemented** (`config.py`, `temporal.py`, `foundation.py`, `tests/unit/test_{config,temporal,foundation}.py`, `configs/models/foundation.yaml`). Verified only on an exploratory, non-conforming runtime (torch 2.2.2 + RMSNorm shim): 77 tests pass; see `research/foundation/validation-plan.md` §1. **Steps 5–6 not run; nothing is verified on the conforming runtime.** None of the steps needs data; 5–6 need money and authorisation (plans in `validation-plan.md`).

1. **`src/rina/architecture/config.py`** — torch-free `FoundationConfig` (fields: `vocab,width,heads,experts,hidden,rank,loops,temporal_schedule,temporal_backend,chunk_size,gate_init,embed_std`), re-exported by `foundation.py`; `configs/models/foundation.yaml` is loaded by it, and a test asserts YAML keys == dataclass fields (runs locally, no torch).
2. **`src/rina/architecture/temporal.py`** — `gated_delta_reference` and `gated_delta_chunk` over `[B,H,T,Dh]` with `valid`/`reset` per R3–R4; port of the archived prototype, no new maths.
3. **`foundation.py`** — consume (2); per-loop states; `valid` input; valid-only load/balance; initialisation per §5; `foundation_loss(...)` implementing R5 + auxiliary term. F0 behaviour = `temporal_schedule="single", temporal_backend="reference", gate_init="default", embed_std=None`; existing F0 tests are re-pointed to that config (no checkpoint, run or corpus depends on the old defaults — `artifacts/` and `data/` are empty).
4. **Tests** (`tests/unit/test_temporal.py`, `test_foundation.py`), reference-based and independent of the implementation under test: R1–R7, chunk≡reference (FP64 tight, FP32 2e-4, chunk boundaries, T not a multiple of chunk), padding invariance, sparse≡dense-oracle routing incl. empty experts / all-on-one-expert, per-depth state isolation, earlier-position gradient >0 iff interleaved, finite gradients, near-tie route flips reported separately.
5. **Gate (needs owner authorisation, ≈$0.01):** run the neural suite on Linux CPU under the locked torch (`cpu_test_suite`, ADR-0004). Until this passes, nothing above counts as verified.
6. **Gate (needs owner-authorised plan on `A100-80GB`):** FP32/BF16 operator and model parity on real shapes, then full forward/backward/optimizer profiling (peak VRAM, tokens/s excluding compile, cost).

**Explicitly excluded from F1:** trainer, tokenizer, data packing, optimizer/LR schedule, growth/transactions, halting, separate plastic schedule, local attention, short convolution/output gate (D3), external kernels, any experiment. Structural-growth invariants from the evidence (inactive experts excluded from softmax/balance via −∞ not by tiny logits, rank growth `[A;A_new],[B,0]`, preserve scales and optimizer moments, exactly one zero-init mechanism) are recorded in `f1/CONTRACT.md §2` and become binding when growth is designed — not before.

## 8. Decisions and blockers

**Decided here (reversible by flag; challenge before step 3):**

- **D1** `interleaved` is the canonical temporal schedule; `single` is the control. *Basis:* §3 (structural + literature; no quality evidence).
- **D2** σ=0.02 embeddings and multiscale gate init are canonical; F0 defaults remain as control arms. *Basis:* §5 (σ is measured; gate init is analytic).
- **D3** No short convolution / output gate / output norm in F1. *Basis:* simplicity. Note the primary source reports worse perplexity without them (400M params/15B tokens, FineWeb-Edu: 28.95 w/o short conv, 29.12 w/o output gate, vs 27.35 full [V]); that scale is ~70× ours, so it is a hypothesis, not a transfer. First ablation if the pilot shows a recall gap.
- **D4** `context_target: 512` is a *training sequence length*, not a context limit (the state is fixed-size); evaluating beyond it is an untested extrapolation.

**Open — owner decision required:**

- **O1 Pre-corpus diagnostics.** Approved corpus = 0. Any learning experiment before a frozen snapshot needs a ruling on procedural *test-bench* streams (copy/recall; never in a corpus) — v0.3 D5 is still unanswered.
- **O2 Vocabulary 8192** is a pre-data choice; the embedding is 37.6% of parameters and the head 59–65% of MACs. Re-decide after the tokenizer can be fitted on the approved train split.
- **O3 Authorisation** for steps 5–6 (Modal CPU, then `A100-80GB`).

**Genuine blockers (not resolvable by design work):**

- **B1 Data:** no registered source, no reviewed document, no tokenizer. Every training or quality claim is blocked (CLAUDE.md hard rules).
- **B2 Runtime:** no torch ≥2.5 on this machine. Neither the F0 tests nor the F1 probes were executed this session; the canonical Linux image has never been built; Modal A100 driver compatibility with the locked CUDA wheels is unverified.
- **B3 Source gaps [U]:** I read GDN, Switch and MoR body text and the Net2Net/LoRA-init abstracts; Net2Net, Arora et al. (recall–throughput; not used here) and the venue of MoR (arXiv comment shows none) are unconfirmed. GDN: "ICLR 2025 camera ready" per arXiv comment only.

## 9. Contradiction register (what was inconsistent, and how it is resolved)

| # | Found | Resolution |
| --- | --- | --- |
| K1 | Two architectures on record: GRU "cell" (`cell.py`, `genesis.yaml` 16 cells, v0.3 spec, old `architecture.md`) vs delta-rule/MoE Foundation (`foundation.py`, `foundation.yaml`) | Foundation is canonical. `cell.py` stays as an independent temporal control; `genesis.yaml` and v0.3 marked superseded (findings kept as history) |
| K2 | v0.3 proved stable/plastic branches are one function class in the cell; F0 reintroduced "plastic" without a schedule | Spec §3: plastic path is a parameterisation only in F1; no plasticity claim |
| K3 | F0 `single` temporal pass vs F1-B interleaved | D1 |
| K4 | F1 CONTRACT gates say **H100**; CLAUDE.md/ADR-0004 mandate `A100-80GB`, no substitution; contract also assumes an "official kernel" not in the lock | A100-80GB only; in-repo PyTorch backend; external kernels comparator-only |
| K5 | CONTRACT: "unchanged F0 behaviour by default" vs choosing a canonical model | No artifact depends on F0 defaults; canonical defaults, F0 via flags |
| K6 | `foundation.yaml`: `max_loops_target: 4`, `physical_stages` (growth concepts) vs "fixed 2 loops, no growth"; `context_target` ambiguous | Keys removed/renamed (D4, §7.1) |
| K7 | F0 default init: N(0,1) tied embedding gives loss 255 vs ln V 9.01 at embedding-only; gates give ≈1-token half-life | D2 |
| K8 | F0 has no padding semantics (padding would write state and enter balance stats); resets do not mask cross-document targets | R4, R5 |
| K9 | CLAUDE.md "verified" commands had drifted: `ruff check .` failed with 244 errors (all in the hash-pinned F1 archive); `pytest --ignore=test_cell.py` failed collection on `test_foundation.py` (torch import) | Fixed this session: archive excluded from ruff (bytes must stay hash-valid); torch tests `importorskip`; re-verified: ruff clean, 165 passed / 2 skipped |
| K10 | Undefined vocabulary in `roadmap.md`/audit/v0.3: RNC, RCF, ANR, MSM, PC, KCE, IEE appear nowhere as definitions | Retired; not part of F1 (`roadmap.md` Gate C reworded) |
| K11 | H2 "compositional routing" and H3 "consolidation" reference mechanisms that do not exist | Kept as not-started in `hypotheses.md`; not testable in F1 |

## 10. Adaptation mechanisms (added 2026-12-04, after the H1 series; ADR-0008, `research/h1/SERIES-CLOSURE.md`)

Evidence labels as above; all numbers are **[V]** from the H1/H1b/H1c logs (3 seeds, one domain, F3-A checkpoints). No continual-learning claim is made.

- **Expert branching** (`growth.branch_expert`): the router (rows, probabilities, offsets) is untouched. A branched expert sends its tokens either to itself (parent) or to a clone (child) by a fixed hard gate `z . dir + bias > 0` (random unit `dir`, bias calibrated on TRAIN tokens for share 0.5). The output weight stays the router probability, so a clone child leaves the function unchanged (measured max |logit delta| 0.0). The balance statistic is computed on the router's own choice; the reported load is the executed load. With no branch the forward is unchanged.
- **Localized adaptation**: `set_child_only` (full-weight child preferred) and `set_plastic_only`. Retention-safe, low learning (0.009-0.032 vs 0.31-0.53 for full-weight training).
- **Rank growth** (`growth.grow_rank`): optional; more plastic learning, F/L not improved.
- **Recursion** (depth > 1): experimental, opt-in (`allow_recursion=True`); depth 3 measured worse than depth 1.
- **Not in Genesis**: router-row activation of untrained clones; unconstrained full-weight adaptation on retained domains.
- Persistence (F4-01, 2026-12-04): the branch tables, router offsets, grown rank and expert count are not part of `state_dict`; `rina.architecture.topology` saves them beside the weights (`branched_checkpoint_state`, sha256 digest) and rebuilds them on a base-architecture model (`restore_branched_checkpoint`). Round trip bit-identical on test tensors (CPU); not yet exercised on GPU.
- Utility subrouter and exploration (F4-01, **designed, not yet run**): `rina.architecture.subrouter` refits the gate from the counterfactual `CE_parent - CE_child` on TRAIN tokens; `Foundation.branch_force/branch_explore_*/branch_trace` are inert hooks (forward unchanged when unset). No benefit is claimed: see `research/f4/f4-01-preregistration.md`.
