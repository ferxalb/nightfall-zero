# RINA Genesis v0.3 — research specification (2026-11-30)

> **SUPERSEDED as architecture by `research/architecture.md` (F1).** The GRU `RecursiveCell` described here is retained only as an independent temporal control. Its derivations and probe findings (§2) remain valid history; hypotheses A, G, R and experiment E1 are not scheduled — R is covered by the canonical isolation/reset tests, and E1 still needs owner decision O1.

Status: **specification only. No hypothesis is supported. Nothing here implements the full architecture, autonomous self-modification, or recursive self-improvement (explicitly out of scope).**
Evidence base: `src/rina/architecture/cell.py` (19 lines), `research/experiments/m01.3-cell-probe/` (run under **torch 2.2.2, non-conforming; exploratory; re-run on canonical Linux before citing**), `research/evidence/registry.md`.

## 1. The cell exactly (width d, rank r; row-vector convention)
```
z   = LayerNorm(x)                                  # γ,β ∈ R^d                          2d params
a   = W_s z + b_s  +  U (D z)                       # W_s ∈ R^{d×d}; D ∈ R^{r×d}; U ∈ R^{d×r} (zero-initialised)
        stable: d²+d        plastic: 2dr (no bias)
g_r = σ(W_ir a + b_ir + W_hr h + b_hr)              # GRUCell(d,d): W_i*,W_h* ∈ R^{d×d}, 6 bias vectors -> 6d²+6d total
g_u = σ(W_iz a + b_iz + W_hz h + b_hz)
n   = tanh(W_in a + b_in + g_r ⊙ (W_hn h + b_hn))
h'  = (1 − g_u) ⊙ n + g_u ⊙ h
y   = x + W_o h' + b_o                              # output Linear: d²+d
returns (y, h')
```
**Parameter count = 8d² + 10d + 2dr.** Verified by instantiation: (d=32,r=4) 8,768; (256,16) 535,040; (1024,64) 8,529,920 — closed form equals `sum(p.numel())` in all three. FLOPs/step ≈ 2·(8d²+2dr) multiply-adds per token (analytic; not measured).
Not implemented despite the roadmap language: RCF/ANR/MSM/PC/KCE/IEE mechanisms, routing, memory, consolidation, update schedules.

## 2. Findings from the derivation and the probe (exploratory)
| Question | Finding | Evidence |
|---|---|---|
| Are the stable and plastic branches functionally distinguishable? | **No, not as a function class.** `W_s z + U D z = (W_s + UD) z`: one linear map; max |diff| vs a merged `nn.Linear` = 5.96e-7 (float32 rounding). They differ only in *parameterisation* (rank-r factorisation, zero-init of U) and any *update schedule* (none exists). This is the LoRA parameterisation (`hu2021lora`). | probe §2 |
| At initialisation does the plastic branch learn? | `U=0` ⇒ `∂L/∂D = 0` exactly (measured 0.0) while `∂L/∂U ≠ 0` (5.2e-3): D receives gradient only after U moves — standard LoRA behaviour. | probe §2 |
| How is recurrent state represented/reset? | `h ∈ R^{B×d}`, returned and passed by the caller; **zero-init/reset is a caller convention, not enforced**; the docstring "never shared across samples" is not guaranteed by the code. No truncation/detach policy exists (full BPTT). | code |
| Gradient stability over long sequences? | At init (d=256, r=16, N(0,1) inputs, 5 seeds), the sensitivity of the final state to the initial state `‖vᵀ∂h_T/∂h_0‖/‖v‖` has median 3.5e-4 (T=16), 9.1e-14 (T=64), **0 (T≥256, float32 underflow)**: the state forgets its past exponentially (GRU update-gate ≈ 0.5, consistent with `pascanu2013`/`hochreiter1997`). Parameter-gradient norm stays ≈ 45–50 and finite for T up to 4096 — dominated by *recent* steps, so finiteness does **not** show long-range credit assignment. | probe §3 |
| State vs persistent knowledge? | State = activation `h`, per-sequence, discarded. Knowledge = weights (θ), updated only by an optimizer. No third category (explicit memory) exists; Titans (`titans2025`) is the nearest prior art for such a third category. | code, registry |
| Composition without uncontrolled growth? | Not implemented. Requirements below. | §4 |
Limits of the probe: one width/rank, N(0,1) inputs, init-time only, no trained weights, one non-conforming torch build, CPU.

## 3. Falsifiable hypotheses (pre-registered; all currently UNTESTED)
- **A (identifiability).** *If* the plastic branch is only a reparameterisation, then, with identical training schedules, a model with `U D` and a model with a dense merged `W_s` reach statistically indistinguishable loss and forgetting. **Falsified if** a paired comparison over ≥5 seeds shows a difference whose 95% CI excludes 0 for forgetting at equal compute. (Expectation from §2: not falsified; the branch matters only through a schedule.)
- **H1′ (localized plasticity).** In a two-phase task sequence, training only `{U,D}` in phase B (all else frozen) yields lower phase-A forgetting than training all parameters, **at no more than a pre-set loss penalty on B**, relative to equal-compute baselines. **Falsified if** forgetting reduction ≤ that of the replay baseline or the B-loss penalty exceeds the margin. Must be reported as a stability–plasticity *frontier*, because freezing 99% of weights reduces forgetting trivially.
- **G (horizon).** A trained cell can carry information across lag L. **Falsified if** recall accuracy at lag L ≥ 64 is at chance for the cell *and* an equal-size plain GRU and LSTM (then the cell adds nothing to horizon), or if gradient clipping/gate-bias init (documented remedies) are required to match baselines.
- **R (reset).** A state-isolation test: output for sample *i* must be bit-identical regardless of other batch members' content/order. **Falsified by any leak.** (A property test, no training needed.)
- **H2/H3** (routing transfer; consolidation across repeated phases) are **not testable** until a cell composition and a consolidation rule exist; do not start them in v0.3.

## 4. Composition without uncontrolled computational growth (design constraints, not implementation)
Fixed cell count K and fixed maximum recursion depth fixed *before* training; routing top-k (k ≪ K) as in `shazeer2017moe`/`fedus2021switch` or halting as in `dehghani2018ut` with a hard cap; compute reported as measured FLOPs and wall time per token; **no parameter growth during or after training** (contrast `rusu2016prognn`); any capacity change is a new, pre-registered model version. Budget invariant tested in unit tests (max FLOPs per token independent of input).

## 5. Baselines (every claim must beat all at matched parameters *and* FLOPs, ≥3 paired seeds, uncertainty reported)
(1) plain `nn.GRU` stack and LSTM; (2) same cell with the plastic branch removed; (3) dense merged `W_s` (tests hypothesis A); (4) LoRA-style freeze schedule on a standard recurrent/transformer baseline; (5) replay baseline (`ibrahim2024`); (6) EWC-style penalty (`kirkpatrick2017`, content unread — read before use); (7) a small transformer; (8) a Mamba/TTT-style state model where feasible (`gu2023mamba`, `sun2024ttt`).

## 6. Mechanisms that require independent validation before any claim
Update schedule (stable vs plastic); state reset/isolation; long-range credit assignment (with clipping and gate init as ablations); memory and consolidation (none exist); routing; compute accounting; bf16 numerical behaviour (Modal job `gpu_bf16`/`gpu_cell_fwd_bwd` checks finiteness only).

## 7. Minimal next neural experiment — **E1 "Branch identity and scheduled-plasticity forgetting" (CPU-sized)**
- **Why this one:** it is the smallest experiment that can falsify the repo's only distinctive structural claim (separable stable/plastic) using the *existing* cell; it needs no routing/memory, and answers A and H1′ together. It does **not** need a GPU (width ≤256; CPU work never gets a GPU).
- **Design:** cell + linear readout; phases A→B of two different next-step prediction tasks over token streams. Arms: (a) joint training all params; (b) freeze all but `{U,D}` in B (H1′); (c) dense-merged `W_s` trained in B on `W_s` only; (d) replay 5% of A during B; (e) EWC. Metrics: A-loss before/after B (forgetting), B final loss, params trained, measured FLOPs/wall-time. ≥5 seeds, paired differences with bootstrap 95% CI; thresholds fixed in advance in `configs/experiments/e1.yaml` (to be written with owner approval of margins). Sanity gates first: R (state isolation) and G-with-GRU-baseline at lag 16/64.
- **Blocking decision for the owner (D5):** training data. Hard rule: *no synthetic training data*. Procedurally generated algorithmic streams (copy/recall) are not LLM-generated, but they are "synthetic" in the ordinary sense; real tokenised text requires the pilot corpus to be human-approved and frozen (approved size is 0). **I have not run any training and will not until you choose:** (i) permit procedural *test-bench* tasks for architecture diagnostics only (never in a corpus), or (ii) wait for an approved snapshot.
- **Not authorised/not done:** any paid compute; any weight update on data in this milestone.
