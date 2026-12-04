# F5 — RiNA Elastic Core: design (before any training)

> **Amendment 1 (2026-12-04):** structured elastic interfaces (SEI) and the compute-matched protocol are in `SEI.md` and in
> `f5-preregistration.md` §A. Dense HiRes stays the reference. UT-128/384 is the prioritised research candidate (not approved).

Date 2026-12-04. Status: **design and isolated prototype; nothing trained, nothing authorized.** Pre-registration:
`research/f5/f5-preregistration.md`. Prototype: `src/rina/architecture/elastic.py` (tests `tests/unit/test_elastic.py`).
Measurements: `research/f5/accounting.json` (`research/f5/accounting.py`). Budget: `research/f5/budget.json`.

## 1. Source: Hierarchical Residuals (HiRes)

Ziteng Wang, Jianqiao Lu, Xinyu Ma, Jintao Zhang, Jun Zhu, Yiyuan Ma, Jianfei Chen. *Hierarchical Residuals: A Minimalist
Decoupling of Residual Width from Compute Width.* arXiv:2610.41711v1 [cs.LG], submitted 30 Oct 2026. Affiliations on the
PDF: Tsinghua University and ByteDance Seed. License CC BY 4.0. The text below was read from the arXiv PDF
(sha256 `c1e37c90d1eb762511e344deaa8e56f479dd76d5de72e3552d59ff68bd6ccaa8`; the HTML version returned 404). Equation numbers
are the paper's.

**Equations.**
- Vanilla PreNorm (1): `x_i = x_{i-1} + F_i(RMSNorm_i(x_{i-1}))`, so residual width = compute width = d.
- Per-sublayer decoupling (2): `x_i = R_i h_{i-1}`, `h_i = h_{i-1} + W_i F_i(RMSNorm_i(x_i))` with dense
  R_i ∈ R^{d×D}, W_i ∈ R^{D×d}. This costs Θ(LDd), which is rejected.
- Hierarchy: 2L sublayers in B blocks.
  - Inside a block (3): the unchanged PreNorm recurrence at width d, `x_{b,2ℓ} = Φ_b(x_{b,0})`.
  - Across blocks (4): `x_{b,0} = R_b h_{b-1}`, `h_b = RMSNorm_b(h_{b-1} + W_b Φ_b(x_{b,0}))`. This is a PostNorm outer residual.
- Endpoints (5): `h_0 = E Embed(t)`, `x_final = H h_B`.
- HiNorm control (6): `x_{b+1,0} = RMSNorm_b(Φ_b(x_{b,0}))`, i.e. regulation without widening.
- Interface stabilisation (7): `R_b = (1-σ(α^R_b)) Π + σ(α^R_b) R̃_b` and `W_b = (1-σ(α^W_b)) Π^T + σ(α^W_b) W̃_b`.
  - Π = [I_d, 0] truncates to the first d coordinates.
  - Each interface has its own scalar logit, initialised to σ = 0.1.

**Initialisation.** All weights are N(0, 0.02²). The interfaces are near the truncation identity (σ = 0.1).
- Direct (ungated) interfaces "initially train worse than the baseline and only later cross below it" (App. D.2.2).
- Without stabilisation the final validation loss is +0.008 worse (Table 3). The paper calls stabilisation "an optimization aid
  rather than a requirement".

**Stability.** PreNorm inside blocks gives backward-pass stability. PostNorm at boundaries resets the outer scale; the
residual RMS grows only inside a block (App. Fig. 6b). Without the boundary norm, validation loss is +0.025 worse but still
beats the baseline.

**Accounting (App. E).**
- Parameters (8): `ΔP = 2BdD + 2dD + BD + (2B+2)`.
- Training FLOPs (9): `ΔC ≈ 12 N (B+1) d D`.
- Activation memory (10): `ΔA = N_mb (B+1) D`.
- I/O (11–12): `ΔIO = B(3D+2d) + 2(D+d)` elements per token.
- The scaling-law FLOPs are `C = T(6P + 12Lsd)`.

**Evidence and its range.**
- 5 dense Transformer sizes, (d, L) = (512, 8) to (1536, 24), 70M–626M parameters, plus OLMoE-1B-7B for 500B tokens.
- n = D/d = 2 and B = 4 are the empirical knees.
  - n = 0.75 is the only point that does not beat HiNorm.
  - Freezing R/W (+0.031), removing the outer residual (+0.032) or the boundary norm (+0.025) each hurts (Table 3, (768, 12), 50B tokens).
- The fitted laws give the baseline 1.30× the FLOPs of HiRes (n = 2) at validation loss 3.00.
- OLMoE: −0.0208 training loss, +1.14 points downstream.

**Outside the paper's evidence** (my reading; the paper does not test these):
- models below 70M parameters;
- weight-shared (looped) depth;
- linear-recurrent temporal mixers;
- top-1 MoE at this scale;
- B = 2;
- the data-limited regime (≤ ~2 tokens per parameter).

Every one of these applies to RiNA. The paper's result is therefore a hypothesis here, not a prior.

## 2. Adaptation to RiNA (what is kept, what maps where)

The Foundation is one Gated DeltaNet temporal core and one top-1 MoE (8 experts, SwiGLU + plastic rank). Both are applied
`loops = 2` times with shared weights and a per-loop depth vector, and the head is weight-tied (`research/architecture.md`).

| HiRes | RiNA Elastic Core |
|---|---|
| block b (2L/B sublayers) | recurrent loop r: temporal sublayer + top-1 MoE sublayer, unchanged, at compute width d |
| B | `loops` = 2 (the loops are the blocks; weights shared, interfaces per loop) |
| R_b, W_b, gate scalars | per-loop `read[r]`, `write[r]`, `interface_logits`; identity-biased, σ = 0.1, N(0, 0.02²) |
| outer PostNorm | `outer_norms[r]` after every loop |
| E, H | `embed_proj` (D×d) after the tied d-wide embedding, `head_proj` (d×D) before `final_norm` and the tied head |
| — | **A1 `entry_norm`**: RMSNorm on h_0 (§3.3); not in the paper |

Kept unchanged:
- Gated DeltaNet (state per loop [H, Dh, Dh] at width d);
- top-1 routing over the routable experts (ExpertPlan);
- plastic rank and rank segments;
- function-preserving growth;
- topology persistence;
- the tied head.

Growth stays exact inside the core: `grow_experts` and `grow_rank` on an `ElasticFoundation` change no output, state or gradient
bit (loop, loop_fused and grouped backends; `test_growth_is_exactly_inert_inside_the_elastic_core`). The only new identity
fields are `elastic_dict()`: mode, D, gate init, std and entry norm. A checkpoint must record them.

**Ultra-thin head count.** At d = 128 the prototype keeps head_dim = 64 (2 heads), as F1 has. The alternative of 4 heads × 32 would
quarter each head's associative memory. The recurrent state per sequence halves either way: 64 KB vs 128 KB per sequence, fp32, 2 loops.

## 3. Mathematics

### 3.1 Parameters and FLOPs (measured; `accounting.json`)

The table uses canonical shapes (V = 8192, hidden = 2d, rank 16, 8 experts top-1, T = 512, chunk_wy).
- Forward FLOPs were counted by `torch.utils.flop_counter` on CPU and include the delta-rule matmuls.
- "Active" means the parameters one token touches: the tied embedding/head, temporal, router, ONE expert, norms, depth and interfaces.
- Interface params exclude the +D entry norm.

| Config | d/D | heads×Dh | total params | active/token | non-emb active | interface params (share of active) | fwd MFLOP/token | vs F1 | interface FLOP share | outer rank bound | saved act. KB/token | rec. state KB/seq | weights+AdamW MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 | 256/256 | 4×64 | 5,575,944 | 2,766,088 | 668,936 | 0 (0.0%) | 7.26 | 1.000 | 0.0% | 256 | 250 | 128 | 85.1 |
| EC-256/512 | 256/512 | 4×64 | 6,363,918 | 3,554,062 | 1,456,910 | 787,462 (22.2%) | 8.83 | 1.217 | 17.8% | 512 | 293 | 128 | 97.1 |
| UT-128/512 | 128/512 | 2×64 | 2,330,250 | 1,613,450 | 564,874 | 394,246 (24.4%) | 3.76 | 0.518 | 20.9% | 384 | 177 | 64 | 35.6 |
| HiNorm-256 | 256/256 | 4×64 | 5,576,712 | 2,766,856 | 669,704 | 512 (0.0%) | 7.26 | 1.000 | 0.0% | 256 | 259 | 128 | 85.1 |
| Thin-128 | 128/128 | 2×64 | 1,935,492 | 1,218,692 | 170,116 | 0 (0.0%) | 2.97 | 0.409 | 0.0% | 128 | 144 | 64 | 29.5 |
| UT-128/384 | 128/384 | 2×64 | 2,231,562 | 1,514,762 | 466,186 | 295,686 (19.5%) | 3.56 | 0.491 | 16.6% | 384 | 169 | 64 | 34.1 |
| F1-dense | 256/256 | 4×64 | 2,764,552 | 2,764,552 | 667,400 | 0 (0.0%) | 7.25 | 0.999 | 0.0% | 256 | 207 | 128 | 42.2 |
| EC-dense | 256/512 | 4×64 | 3,552,526 | 3,552,526 | 1,455,374 | 787,462 (22.2%) | 8.82 | 1.216 | 17.8% | 512 | 250 | 128 | 54.2 |
| F1-loop1 | 256/256 | 4×64 | 5,575,688 | 2,765,832 | 668,680 | 0 (0.0%) | 5.73 | 0.789 | 0.0% | 256 | 167 | 64 | 85.1 |
| EC-loop1 | 256/512 | 4×64 | 6,101,004 | 3,291,148 | 1,193,996 | 524,804 (15.9%) | 6.77 | 0.933 | 15.5% | 512 | 197 | 64 | 93.1 |
| EC-256/512-paper | 256/512 | 4×64 | 6,363,406 | 3,553,550 | 1,456,398 | 787,462 (22.2%) | 8.83 | 1.217 | 17.8% | 512 | 287 | 128 | 97.1 |

Exactness checks (tests):
- The parameter overhead equals eq. (8) with B = loops for three shapes.
- The measured forward-FLOP difference between HiRes and the same core equals `2·2(B+1)dD` per token exactly. This is eq. (9)'s forward third.
- F1 = 5,575,944 parameters.

Training FLOPs ≈ 3× forward (an estimate, not a measurement). Weights + AdamW = 16 B/param fp32. Saved activations are an
upper bound measured with autograd saved-tensor hooks (views may be counted twice).

### 3.2 Findings that decide the design

1. **The interfaces are not amortised at RiNA scale.** The paper amortises 2(B+1)dD over L/B layers of ~12d² each. RiNA has
   2 weight-shared loops and a top-1 MoE, so the whole non-embedding active core is only 669k parameters.
   - EC-256/512's interfaces (787k) are larger than that core: +118% non-embedding active parameters, +21.7% forward FLOPs per token.
   - To win at **matched compute**, EC must therefore beat F1 by more than 1.217× compute efficiency. The paper's fitted
     gain is 1.30× at 70M–626M. This is a sharp, falsifiable prediction (H5-1).
2. **The LM head dominates compute.** The tied V×d head is 4.19 of F1's 7.26 MFLOP/token (58%). Compute width d is therefore
   the largest single compute lever: Thin-128 costs 0.409× F1. Ultra-thin's premise is a narrow head and narrow
   core with a wide residual memory. Its cost is 0.518× F1, of which 21% is interfaces.
3. **Outer-state rank bound.** Before every boundary norm the outer state is `E e + Σ_r W_r x_r`. RMSNorm multiplies each token by a
   scalar and by a fixed diagonal gain, which maps a subspace to one of equal dimension. So the final outer state lies in a fixed
   subspace of dimension ≤ min(D, (B+1)d).
   - For UT-128/512 that is ≤ 384 of 512 dimensions. Verified numerically: rank exactly 24 = (2+1)·8 for d = 8, D = 40
     (`test_outer_state_rank_is_bounded_by_loops_plus_one_times_compute_width`).
   - UT-128/512 therefore spends 98,560 parameters and 0.027× F1 compute on directions it cannot reach. UT-128/384 has
     the same reachable dimension and is the rank-matched control.
   - EC-256/512 is not affected ((B+1)d = 768 ≥ 512).
   - In general, with RiNA's B = 2 the useful expansion is n ≤ B+1 = 3.
4. **Recurrence makes the scale of what each loop reads matter (A1).** The loops share weights.
   - In F1, loop 0 reads the embedding (RMS 0.020) and makes a 6.5× relative update; loop 1 reads RMS 0.13 and updates 1.04×.
   - With a PostNorm boundary and no entry norm (paper-faithful), loop 1 reads RMS 1.27 and its relative update collapses to
     0.107, while loop 0 still makes 8.1×. The same weights act at two scales ~80× apart (RMS 0.016 vs 1.273), and the second loop is nearly muted at init.
   - With A1 (`entry_norm`) both loops read the same scale and update 0.103× (EC), 0.081× (UT), 0.13× (HiNorm). That is
     the regime HiRes blocks b ≥ 2 run in. Measured in `accounting.json` (`per_loop_at_init`); asserted in `test_entry_norm_*`.
   - A1 costs D parameters and one norm. The paper-faithful variant stays as a control arm.

### 3.3 Gradient flow

- **Inside a loop.** The path is PreNorm with an identity path, unchanged.
- **At a boundary.** `h_r = g ⊙ u / rms(u)` with `u = h_{r-1} + W_r x'_r`, so
  `∂h_r/∂u = diag(g)/rms(u) · (I − û û^T / D)`, where û = u/rms(u).
  - The radial component is removed; tangential gradients are scaled by g/rms(u).
  - With A1 and unit-scale states, rms(u) ≈ 1–2 at init, so the outer path neither explodes nor vanishes over B = 2 boundaries.
    This is the attenuation the paper accepts in exchange for scale control.
- **Through an interface.** `R_r = 0.9 Π + 0.1 R̃`, so the top d singular values are ≈ 0.9 and gradient reaches the first d outer
  coordinates almost unchanged. The other D−d coordinates receive gradient only through σ·R̃ and σ·W̃ (≈ 0.1·0.02·√D).
  The gates σ start at 0.1 and receive non-zero gradient at init (`test_every_parameter_receives_gradient_and_gates_learn`).
- **Measured gradient norms at init** (∂L/∂(input of the last loop's temporal norm), T = 512):
  - F1: 0.145. HiNorm: 0.0029. EC: 0.00081 (about 180× smaller than F1).
  - That loop's input RMS is 0.132 in F1 and 1.273 in EC. The PreNorm's 1/rms explains about 10× of the 180×. The rest is attenuation on
    the path back from the loss, through the boundary norm(s) and the head interface. It is measured, not decomposed further.
  - **Consequence:** an F1-tuned learning rate does not transfer. Every arm gets the same small pre-registered LR sweep (pre-registration §2).

### 3.4 Interface (representational) cost

Each loop reads a rank-≤d linear view of the outer state and writes back a rank-≤d update. In EC two loops can address
2d = 512 = D directions. In UT, 2d = 256 directions are written per pass while the embedding E supplies another d. The
interfaces cost 15.5–20.9% of forward FLOPs and 16–24% of active parameters. They are dense GEMMs with no special kernel
(paper App. F), and they add (B+1)·D saved elements per token: 293 vs 250 KB/token measured for EC vs F1.

## 4. Controls (dense and recurrent)

| Control | Isolates |
|---|---|
| HiNorm-256 (+A1) | regulation without widening (paper eq. 6) |
| Thin-128 | the width reduction in Ultra-thin |
| UT-128/384 | the rank bound: same reachable dimension as UT-128/512, fewer params |
| F1-dense, EC-dense | MoE vs dense FFN. One routable expert (the other has router offset −inf), so the kernels are identical and the active FLOPs equal |
| F1-loop1, EC-loop1 | weight-shared recurrence (loops 2 vs 1) |
| EC-256/512-paper | A1 off (paper-faithful) |

## 5. Data

F5 must not read repeated F3-A exposures as new knowledge (F4-02 showed F3-A holds nothing the checkpoints have not
seen 4.9 times). F5 trains **from scratch, one pass**, so every token is new to every arm. Even so, the comparison needs the
first corpus release after v1:
- **v1** (snapshot `1c148df3…`, 1,162 documents, 6.66M train positions) is the only frozen release today.
- **1,498 candidates** are pending technical admission (`research/f3/DATASET-HF.md`).

Data gate D1: F5 training waits for a frozen release (v2 or later) that contains at least one new admitted document family.
The run uses one pass over its train split, held-out validation and test from the same release, and a split of documents
new since v1 reported separately. Approved corpus growth since v1 is **0** until that release is frozen. Nothing in F5 creates
or admits data.

**Update 2026-12-04 (amendment 1).** F5 trains only on the new release's documents that are not v1/F3-A. The HF dataset gained
a "promoted" set of 2,483 documents (commit `c97e4f47`), which is not yet a frozen, repo-verified snapshot, so D1 is still not
met. See `CORPUS-REQUEST.md`.

## 6. What is not introduced

No subquadratic memory, no adaptive halting, no new routing or growth mechanism, no change to `Foundation`, and no
training before the pre-registration is signed.
