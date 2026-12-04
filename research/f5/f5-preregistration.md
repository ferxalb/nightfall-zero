# F5 — RiNA Elastic Core: pre-registration

Date 2026-12-04. Status: **registered design, NOT authorized, NOT run.** Design and measurements: `research/f5/DESIGN.md`.
Changing anything below after the first training step requires an erratum in this file, dated and justified, and it invalidates
any affected comparison.

## 1. Question

Does decoupling RiNA's residual width from its compute width (HiRes, arXiv:2610.41711, adapted per DESIGN §2) increase
**language-modelling quality per unit of training compute**? The question is not parameters, and not loss per step.

## 2. Arms (one pass, from scratch, 3 seeds each)

- **Phase A (primary):** F1 (256/256), EC-256/512, UT-128/512, HiNorm-256, Thin-128, UT-128/384.
- **Phase B (controls, only after A is judged, separate authorization):** F1-dense, EC-dense, F1-loop1, EC-loop1, EC-256/512-paper.

Fixed for all arms:
- shapes as in DESIGN §3.1;
- top-1 MoE with 8 experts (dense controls: 1 routable);
- loops = 2 (loop1 controls: 1);
- `chunk_wy`, `grouped` dispatch;
- tied head, vocab 8192, the frozen tokenizer, T = 512;
- AdamW (β = 0.9/0.95, wd 0.1), cosine schedule with 2% warmup, gradient clip 1.0;
- interface gate σ = 0.1, init std 0.02, A1 entry norm on (off only in EC-paper);
- seeds 20261210, 20261211, 20261212.

**Learning rate.** Every arm gets the same 3-point sweep {3e-4, 1e-3, 3e-3}, on seed 20261210 only, over the first 10% of
its tokens. The lowest validation CE picks the arm's LR, which is then frozen for all seeds. The sweep's compute is reported and
counted in the budget (§7). Its reason is that F1-tuned LRs do not transfer: inner input scales and gradients differ by 10–180× across arms (DESIGN §3.2–3.3).

## 3. Data (gate D1)

- The first frozen corpus release after v1, read only through `rina.data.snapshots.load_snapshot`.
- One pass over its train split, so no token is repeated within an arm.
- Validation and test are that release's held-out splits.
- The documents new since v1 are evaluated separately and labelled "new-family held-out".
- Training is blocked until the release exists. Its snapshot id, HF commit and tokenizer hash are bound into the authorization.

## 4. Measurements

- Validation CE (nats/token) every 5% of tokens, logged against analytic training FLOPs (3 × measured forward FLOPs per token
  × tokens) and against wall-clock;
- test CE at the end;
- new-family held-out CE;
- train-probe CE (memorisation gap);
- per-loop input RMS and relative update;
- outer-state effective rank (singular values > 1e-5·max) on 4096 validation tokens;
- interface gate values σ;
- expert load and balance;
- measured tokens/s and peak memory.

## 5. Hypotheses and decision rules (fixed now)

Compute-matched comparison point: C* = the smallest one-pass training compute among the arms being compared. Every arm
is evaluated at C* by linear interpolation in log-compute between its two nearest evaluations, so every arm is inside its first pass.

Δ = CE(arm X) − CE(reference) at C*, mean over 3 seeds. An effect is **supported** when Δ < −max(0.01 nats, 2·s), where
s = the standard deviation of the paired per-seed differences, in 3/3 seeds of the same sign. It is **refuted** when Δ > +max(0.01, 2·s).
Anything else is **inconclusive**.

- **H5-1 (Elastic Core):** EC-256/512 beats F1 at C*(EC, F1). DESIGN §3.2(1) predicts this needs > 1.217× compute efficiency.
- **H5-2 (regulation vs widening):** HiNorm-256 vs F1, and EC-256/512 vs HiNorm-256, at C*. This separates the paper's two sources of gain.
- **H5-3 (Ultra-thin):** UT-128/512 beats Thin-128 at C*(UT, Thin), and is reported against F1 at C*(UT, F1).
- **H5-4 (rank bound):** UT-128/384 is not worse than UT-128/512 at C* (|Δ| ≤ max(0.01, 2·s)) and UT-128/512's measured outer rank
  ≤ 384. If 128/512 is better, the bound does not limit this regime, and that will be reported.
- **H5-5 (efficiency frontier):** the arm with the lowest CE at the largest common compute, and the Pareto set of (compute, CE)
  over all six arms, are reported as observed, with no selection threshold.
- **Phase B (if run):** MoE vs dense, recurrence vs single loop, and A1 vs paper-faithful, with the same rule at their C*.

## 6. Stop rules

Stop an arm, and record it, on any of:
- non-finite loss or gradient;
- loss > ln V + 1 after warmup;
- any failed integrity check (snapshot verify, tokenizer hash, protected checkpoints unchanged, state-dict round trip bitwise).

No arm is re-run with changed settings inside F5. A changed setting is a new experiment.

## 7. Budget (independent of the closed H1 → F4 campaign)

Proposal, from `research/f5/budget.json`. The estimates come from measured F4-02 A100 throughput, scaled by measured FLOP
ratios with a 0.6 floor.

| Phase | Jobs | Expected USD | Worst case USD |
|---|---|---|---|
| A0 profile on A100-80GB (throughput, memory, 50 steps per arm, 11 arms) | 1 | 0.33 | 0.89 |
| A primary (6 arms × 3 seeds, 10M tokens each) | 3 | 1.83 | 3.50 |
| B controls (5 arms × 3 seeds) | 3 | 1.85 | 3.55 |
| checkpoint publication (CPU) | 1 | 0.02 | 0.06 |
| **Total** | | **4.03** | **8.01** |

Sensitivity: if the release yields 20M train tokens, phase A costs USD 2.81 expected and 5.46 worst.

Proposed limits, each with its own owner authorization:
- A0 + A, including the LR sweep: USD 5.00. The sweep is 6 arms × 3 LRs × 10% of tokens ≈ 0.3 of one phase-A job, about USD 0.18
  expected and 0.35 worst, so A0 + sweep + A is at most 0.89 + 0.35 + 3.50 = 4.74 worst case;
- B: USD 4.00;
- F5 cumulative: USD 9.00.

A0 runs first and replaces the time estimates with measurements. A and B are re-costed from A0 before signing.

---

## Amendment 1 (2026-12-04, registered BEFORE any F5 training step; no F5 run exists)

Reason: the owner's F5 Structured Elastic Core review. Dense HiRes interfaces are too costly at this scale (SEI.md §1); the LR
sweep and the C\* comparison were not compute-matched; the equivalence rule widened with variance. **Where this amendment and
§2–§7 above disagree, the amendment governs.** §2–§7 stay in the file as the record of what was registered first.

### A1. Arms

- **Phase A (primary), 6 arms:**
  - F1 (256/256);
  - Thin-128;
  - HiNorm-128 (thin regulation-only control);
  - **UT-128/384** dense HiRes, the prioritised research candidate, not approved;
  - **UT-128/384-SEI-r32** (block projection, low rank r\* = 32 per SEI.md §5, rule not met, default recorded);
  - EC-256/512 dense, the paper-regime reference.
- **Phase B (controls, separate authorization, only after A is judged), 8 arms:** UT-128/512, UT-128/384-block (dense with block
  projection: separates Π from the low-rank correction), HiNorm-256, F1-dense, EC-dense, F1-loop1, EC-loop1, EC-256/512-paper.
- Every arm is as in §2 otherwise: A1 entry norm on except EC-paper, σ = 0.1, seeds 20261210–12.
- SEI factors use the structure-aware LR multipliers of arXiv:2406.06248 §3.2 (`structure_aware_lr_multipliers()`), fixed, not swept.
- Exact configurations: `infra/modal/f5_profile.py::ARMS`.

### A2. Equal-compute comparison (replaces §5's C\* interpolation as the primary comparison)

The old rule evaluated the more expensive arm in the middle of its own cosine schedule, before its learning rate had decayed. That
biases the comparison toward the cheaper arm. Now:
- every arm of a phase gets the same training compute C = 3 · f_min · N_train, where f_min is the forward FLOPs per token of the
  phase's cheapest arm (measured, `accounting.json`; re-measured by A0) and N_train is the train split's size;
- an arm with forward cost f trains on the first N_arm = C / (3 f) tokens of the same ordered token stream. That is at most one
  pass, so no token is ever repeated;
- each arm has its own complete schedule (2% warmup, cosine to 10% of peak) ending at C;
- the primary comparison is validation CE at the end of schedule, at equal C;
- the interpolated-curve comparison of §5 and a matched-token comparison are reported as secondary, with no claim.

At N_train = 10M, phase A trains these tokens per arm:

| F1 | Thin-128 | HiNorm-128 | UT-128/384 | UT-128/384-SEI-r32 | EC-256/512 |
|---|---|---|---|---|---|
| 4.09M | 10.0M | 10.0M | 8.34M | 9.38M | 3.37M |

### A3. LR selection at equal compute (replaces §2 "Learning rate")

- Every arm is swept over lr ∈ {3e-4, 1e-3, 3e-3}, on seed 20261210, on the same ordered stream.
- Each sweep run uses **25% of C** (the same compute for every arm and every LR), with its own complete schedule.
- The LR with the lowest validation CE at the end of that schedule is selected and frozen for all three seeds.
- If the selected LR is at a grid edge, ONE extension point is run beyond that edge (×√10: 9.5e-5 or 9.5e-3), with a new
  selection by the same rule. There is no further extension; an edge choice after extension is reported as such.
- Sweep runs are discarded models and never checkpoints of record. Their compute is reported and budgeted (A6).

### A4. Statistical decision rules (replace §5's rule; code `src/rina/training/f5_criteria.py`, thresholds digest `33ea9bb8574baee602e07c55e3f8125d2ddc406035d76636c0e63f7dd63ac88a`)

The statistics are paired over the 3 seeds: d_i = CE(X) − CE(ref), with mean m, sd s and se = s/√3, df = 2. The t quantiles are
exact (t₀.₉₅ = 2.920, t₀.₉₇₅ = 4.303, t₁₋₀.₀₅/₃ = 5.339).

- **Superiority:** one-sided p(t = −m/se) ≤ α **and** m ≤ −0.01 nats.
- **Non-inferiority:** p(t = (0.01 − m)/se) ≤ α.
- **Equivalence (TOST):** both one-sided tests against ±0.01 have p ≤ α, i.e. the 90% CI lies inside ±0.01. This replaces
  |Δ| ≤ max(0.01, 2s), which called noisier results more equivalent.
- A result that is significantly **worse** (p ≤ α and m ≥ +0.01) is reported as "refuted (worse)". Anything else is
  "inconclusive". Each verdict states its CI.

**Confirmatory family**, with Holm correction at family-wise α = 0.05:
- **C1:** UT-128/384 superior to Thin-128. Does the elastic residual help the ultra-thin core at equal compute?
- **C2:** UT-128/384-SEI-r32 non-inferior to UT-128/384, margin 0.01. Do structured interfaces cost no quality at equal compute?
- **C3:** EC-256/512 superior to F1.

**Exploratory** (α = 0.05 each, no claim):
- E1: HiNorm-128 vs Thin-128;
- E2: UT-128/384 vs HiNorm-128;
- E3: SEI vs dense UT, equivalence;
- E4: UT-128/384 vs F1;
- E5: SEI vs F1.

H5-5 (Pareto set) is reported as observed. With 3 seeds, C1 and C3 need consistent effects (Holm's first step needs t ≥ 5.34).
A null result is a result and is reported.

### A5. Data (refines §3; gate D1 unchanged)

- **Training set.** F5 trains on the documents of the first frozen release after v1 that are **not** v1 / F3-A documents. No F3-A
  document is trained on again.
- **Validation and test** come from that release's held-out splits, also excluding v1.
- **Old-family evaluation.** v1 validation is used for evaluation only.
- **Access.** Reads go only through `rina.data.snapshots.load_snapshot`, and the snapshot id, HF commit and tokenizer hash are
  bound into the training authorization.
- **Gate status 2026-12-04:** NOT met. See `research/f5/CORPUS-REQUEST.md`.

### A6. Budget (replaces §7; `research/f5/budget.py` writes `budget.json`)

The estimates come from measured F4-02 A100 throughput, scaled by measured FLOP ratios with a 0.6 floor; A0 replaces them before
any training authorization. Worst cases run each job to its timeout (2× estimate, at least 900 s).

| Phase | Expected USD | Worst case USD |
|---|---|---|
| A0 profile (registered `gpu_f5_profile`, plan `58f75f9c…`) | 0.24 | 0.73 |
| A: LR sweeps (6 arms × 3 LR + edge extensions, 25% of C each) | 1.24 | 2.70 |
| A: main (6 arms, equal compute, 3 seeds = 3 jobs) | 2.12 | 4.08 |
| B: sweeps + main (8 arms, only after A) | 4.10 | 8.36 |
| checkpoint publication (CPU) | 0.02 | 0.06 |
| **Total** | **7.72** | **15.94** |

Sensitivity: N_train = 20M puts phase A at 4.13 expected and 8.39 worst.

Proposed limits, each with its own owner authorization; nothing is signed:
- **A0: USD 1.00.** Its draft is `research/f5/authorization-a0-profile.draft.json`, and A0 is the only F5 job prepared to run.
- **A (sweeps + main): USD 7.00**, re-costed from A0 before signing.
- **B:** proposed only after A is judged and re-costed.
- **F5 cumulative through A and publication: USD 8.80** (0.73 + 6.79 + 0.06 worst, plus a 1.22 margin for delayed billing).
- The amounts proposed in §7 above (A0+A 5.00, cumulative 9.00) are **withdrawn**: they did not include the compute-matched sweeps.
