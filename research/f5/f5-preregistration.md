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
