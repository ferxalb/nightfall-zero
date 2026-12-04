# F5 — RiNA Structured Elastic Interfaces (SEI): design and CPU evaluation (before any training)

Date 2026-12-04. Status: **isolated prototype, measured on CPU, NOT trained.** The code is mode `"sei"` of
`src/rina/architecture/elastic.py`, tested in `tests/unit/test_elastic.py`. The evaluation is `research/f5/sei_eval.py`, which
writes `sei_eval.json`. The rank rule was fixed before the evaluation ran, in `SEI-RULE.md`. Dense HiRes (`mode="hires"`)
stays the experimental reference.

## 1. Why

Dense HiRes interfaces cost 2(B+1)·d·D parameters and 4(B+1)·d·D forward FLOPs per token (DESIGN §3.1).
- At EC-256/512 that is 787k parameters, more than F1's whole non-embedding active core (669k), and +21.7% forward FLOPs.
- At UT-128/384 it is +19.8% forward FLOPs over the Thin-128 core it widens: 3.561M against 2.972M per token, measured.

The question is whether the interfaces can be structured so that most of that cost disappears while their function stays.

## 2. Sources (read from the papers, not from memory)

- **Monarch** (Dao et al. 2022, arXiv:2204.00595 v1).
  - Def. 3.1: M = P L Pᵀ R, with L and R block-diagonal and P the reshape–transpose permutation.
  - Rectangular matrices: larger or rectangular blocks (§3.1, app. C).
  - Training: 2–4 blocks, 25–50% of the dense parameters (§4).
- **Compute Better Spent** (Qiu et al., ICML 2024, arXiv:2406.06248 v1).
  - Table 1: low-rank costs 2rd parameters and FLOPs; Monarch costs 2d²/b.
  - §3.2: treat a structured layer as a deep linear network of dense factors G_i with fixed norm-preserving maps between them.
  - Initialise each G_i with σ = Θ(√(min(dⁱ_in, dⁱ_out))/dⁱ_in).
  - Adam learning rate κ_i·η\* with κ_i = (d_in/dⁱ_in)·δ_i and the heuristic δ_i = 1/k, where k is the number of learnable factors.
  - Zero-initialise the last factor of a residual map.
  - App.: V ~ N(0, 1/d_in) for low rank; 1/(r·d_in) gave vanishing gradients.
- **Building on Efficient Foundations** (Wei et al., NeurIPS 2024, arXiv:2406.16450 v2).
  - LowRank, BlockShuffle (Monarch-like) and BlockDense.
  - The factorisation UV adds symmetries (UV = UC·C⁻¹V), which causes loss spikes at high LR and slow convergence at low LR (Fig. 3).
  - Self-guided training, o = α·Wx + (1−α)·U(Vx) with α cosine-annealed to 0, as a remedy that costs dense compute while α > 0.

## 3. Design

Every one of the 2(B+1) interfaces (read_r, write_r, E, H) is

    I_j = (1 − s_j) Π_j + s_j C_j,      s_j = σ(α_j) initialised to 0.1 (HiRes eq. 7, unchanged)

**Π_j, the structural projection.** Parameter-free and 0 FLOPs: a slice or a zero-pad, never a matmul.
- `trunc` is the paper's [I_d, 0] for every interface.
- `block` gives each written vector its own d-block: embedding → block 0, loop r writes block r+1, loop r reads block r, and the
  head reads block B. Offsets wrap modulo D, and D must be a multiple of d.
- With zero corrections, block-Π stores e, x₀′, …, x_{B−1}′ in disjoint blocks. Each loop reads exactly the vector the vanilla
  residual stream would hand it, up to the boundary RMSNorm's per-token scale.

**C_j, the learned correction**, applied in factored form:
- `lowrank`: C = U V with rank k. Parameters k(d_in + d_out); forward FLOPs 2k(d_in + d_out) per token.
  Initialisation: V ~ N(0, 1/d_in) and U = 0 (CBS §3.2 and appendix), so every interface starts at exactly (1−s)Π.
- `monarch`: rectangular Monarch with m blocks. Parameters d_in·d_out/m + d_out·m.
  Initialisation: R ~ N(0, m/d_in) per block and L = 0.
- Structure-aware LR multipliers per CBS (`structure_aware_lr_multipliers()`). For low rank, κ_V = 1/2 and κ_U = d_in/(2k).
  These are fixed by the paper's rule; they are not tuned.

**Kept unchanged:** Gated DeltaNet temporal core, top-1 MoE with plastic rank, ExpertPlan, functional growth (experts and rank
segments, tested bit-inert inside SEI on 3 backends × 2 growths), weight-shared recurrence, entry norm A1, and the outer
RMSNorms.

**Not adopted:** self-guided training. It needs the dense W forward and backward while α > 0, which spends exactly the compute SEI
removes. It is a registered candidate if C2 (below) fails.

## 4. Mathematics (exact formulas; every one checked against instantiated models and FlopCounterMode in tests)

### 4.1 Parameters and FLOPs

For d = 128, D = 384, B = 2. The overhead includes the outer norms, gates and entry norm. The core is Thin-128, 2.972M forward
FLOPs per token.

| Interfaces | Overhead params | Interface fwd FLOPs/token | vs dense | Total fwd FLOPs/token | vs Thin-128 |
|---|---|---|---|---|---|
| dense HiRes (trunc or block) | 296,070 | 589,824 | 1.000 | 3.561M | +19.8% |
| SEI low-rank r=16 | 50,310 | 98,304 | 0.167 | 3.070M | +3.3% |
| SEI low-rank r=32 | 99,462 | 196,608 | 0.333 | 3.168M | +6.6% |
| SEI low-rank r=64 | 197,766 | 393,216 | 0.667 | 3.365M | +13.2% |
| SEI Monarch m=4 | 81,030 | 159,744 | 0.271 | 3.131M | +5.4% |

The general forms:
- dense interfaces: 4(B+1)dD FLOPs per token;
- low rank: 4(B+1)k(d+D), smaller than dense iff k < dD/(d+D), which is 96 at 128/384 and 170.7 at 256/512;
- Monarch: 2(B+1)(2dD/m + (d+D)m).

At EC-256/512, r=32 costs 0.1875 of the dense interface FLOPs, and the forward is 7.553M against 8.831M dense (F1 is 7.258M).

### 4.2 Effective representational rank and subspace coverage

Before each boundary norm the outer state is E e + Σ_r W_r x_r′ (DESIGN §3.4), so:
- dense or block-Π: rank ≤ min(D, (B+1)d);
- trunc-Π with low-rank corrections: rank ≤ min(D, d + (B+1)k). Each correction adds at most k directions outside Π's d.

Measured on the last outer state, 4×512 test tokens, 3 seeds:

| Interfaces | Numerical rank (> 1e-5·σ₁) | Entropy effective rank |
|---|---|---|
| dense trunc (paper), init | 306–310 | 127 |
| block-Π (dense or SEI), init and perturbed | 384 = (B+1)d | 151 |
| SEI trunc, init (zero corrections) | 128 | 127 |
| SEI trunc, perturbed, r = 16 / 32 / 64 | 176 / 224 / 320 | 127–128 |

The SEI-trunc ranks equal d + (B+1)k exactly. The dense-trunc rank above d comes only from s·R̃ with R̃ ~ 0.02, so the entropy rank
stays at d. Block-Π fills the whole bound at zero cost; trunc-Π does not, whatever the correction.

**Subspace coverage of learning.** G is the gradient of the loss with respect to each effective interface matrix, taken from the
dense materialisation. The metric is the cosine between G and the first-order change one SEI step makes, dM = J K Jᵀ G, with
K = I or the structure-aware K. For low rank we also measure the energy fraction of G inside the tangent space {A V + U B}.
Results are means over 6 interfaces × 3 seeds at UT-128/384:

| | r=16 | r=32 | r=64 | Monarch-4 |
|---|---|---|---|---|
| cos, structure-aware K, perturbed point (rule metric A) | 0.332 | 0.445 | 0.576 | 0.250 |
| cos, K = I, perturbed | 0.282 | 0.402 | 0.563 | 0.427 |
| tangent energy fraction, perturbed | 0.161 | 0.311 | 0.583 | — |
| cos at init (U = 0, L = 0) | 0.266 | 0.361 | 0.479 | 0.136 |
| tangent energy fraction at init | 0.084 | 0.166 | 0.334 | — |

Reading. The interface gradient is **not** low-rank at initialisation: the energy captured grows about linearly with k and does not
saturate by k = 64. A low-rank interface will therefore follow the dense one only partly per step. Whether that costs quality is an
empirical question, and it is confirmatory hypothesis C2. For Monarch-4, the δ = 1/k heuristic multipliers lower the alignment
(0.25 against 0.43 with K = I). CBS itself says δ_i can be tuned around 1/k.

### 4.3 Gradient flow and stability

Measured at init, UT-128/384, batch 1 × 512 test tokens:
- **Block-Π.** The gradient reaching the last loop's temporal-norm input is 2.0e-3, against 3.7e-4 with trunc (5.5×). The gradient
  at the outer state after loop 0 is 1.43e-2, against 5.8e-3.
- **Loop 1 under block-Π.** It reads a unit-scale block (input RMS 0.98, relative update 0.149) instead of trunc's 1.56 / 0.094.
- **Interface spectral norms.** The largest effective-interface norm is 0.90 at init (dense 0.93) and 1.13–1.25 at the perturbed
  point. No interface amplifies by more than 1.25×.
- **Non-finite values.** None anywhere (`all_finite` per row).
- **Optimisation risk not visible here.** The UV symmetry (Wei et al.) needs training to show up: loss spikes at high LR and slow
  convergence at low LR. It is why the LR sweep (amendment §A3) covers each arm separately.

### 4.4 Memory and execution cost (CPU, measured; no GPU claim)

- **Saved activations** in an fp32 forward at batch 1, T = 512, per token:
  - dense 174,241 B;
  - SEI r16 / r32 / r64: 180,386 / 181,154 / 182,690 B (+3.5% to +4.8%);
  - Monarch 186,386 B (+7.0%).
  SEI saves FLOPs, not activation memory: the factored intermediates and the gate products are stored for backward. The
  parameter-free Π matrices built per forward in the dense path are O(B·d·D) and are amortised over all tokens. In
  `accounting.json` they moved the dense rows' figure by 0.8–2.0 kB per token at batch 1 and T = 512. That is 0.4–1.0 MB per
  forward, a fixed cost that does not grow with the number of tokens. The earlier rows are in git history.
- **Parameters plus AdamW state** (16 bytes per parameter):
  - dense 4.74 MB;
  - SEI r32 1.59 MB.
- **CPU wall time** for forward plus backward at batch 1 is 0.06–0.10 s for every variant, with no consistent ordering. At this
  size the CPU is overhead-bound, so it supports no speed claim. A0 measures A100 tokens/s and peak memory per arm.

### 4.5 Functional preservation and checkpoint compatibility

- **`to_dense_hires()`.** Materialises an SEI model into a dense HiRes model with the same projection, gates, norms and core, where
  R̃ = C exactly. Logits, state and loss agree within 1e-5 in the tests (about 1e-7 observed), and A0 re-checks this on CUDA with a
  1e-4 tolerance. Every SEI checkpoint is therefore a valid dense-HiRes checkpoint, and dense HiRes stays the reference.
- **`grow_interface_rank(k′)`.** Adds zero U columns and N(0, 1/d_in) V rows, so the function is preserved. The test asserts this
  within 1e-6; the result was bitwise on CPU at the test shapes, but BLAS does not guarantee the accumulation order.
- **Growth.** Inert expert and rank growth inside SEI is bit-exact on the loop, loop_fused and grouped backends.
- **State dict.** The round trip is bitwise; `elastic_dict()` records the projection, correction, rank and blocks.

## 5. Rank selection (rule in SEI-RULE.md, applied mechanically by `sei_eval.select`)

| r | A(r) | A(r)/A(64) | F(r) | stable |
|---|---|---|---|---|
| 16 | 0.332 | 0.58 | 0.167 | yes |
| 32 | 0.445 | 0.77 | 0.333 | yes |
| 64 | 0.576 | 1.00 | 0.667 | yes |

**The rule was not met.**
- No r has both A(r) ≥ 0.9·A(64) and F(r) ≤ 0.5: alignment does not saturate, and r = 64 costs two thirds of the dense FLOPs.
- As pre-specified, **r\* = 32** is recorded as the default and flagged "rule not met".
- Phase A trains exactly one SEI arm, UT-128/384-SEI-r32 with block projection. No other rank is trained in phase A.

## 6. Status of the candidates

- **Dense HiRes UT-128/384** is the research candidate for the ultra-thin core. It is prioritised, not approved: confirmatory C1
  decides it.
- **SEI-r32** is the structured alternative, judged against dense HiRes by C2 (non-inferiority at equal compute). If C2 fails,
  self-guided training or a larger rank is the next registered experiment, not a silent change.
- **EC-256/512** (C3) is kept as the reference for the paper's regime.
