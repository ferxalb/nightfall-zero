# F4-02: elastic continual learning — pre-registration (2026-12-04)

Status: **NOT RUN. Pending owner authorization** (`f4-02-authorization.draft.json`, unsigned). Hypotheses and thresholds below are fixed before any F4-02 training and bound by `rina.training.f4_02_criteria.thresholds_digest()` (the authorization must carry it). They are not edited after seeing results; failing criteria and negative results are kept.

## Where F4-01 left us (read from `84073da`, `research/f4/analysis.md`, ADR-0009)
Global adaptation with replay (a4) learned 0.218 CE on `programming` with other domains improving (-0.033 forgetting), 4.9-6.8x any structural arm, at 2.6x analytic FLOPs. The F3-A checkpoint (1000 updates) is far from converged, so a4's gain on every domain may be plain continued training. ADR-0009: persistence adopted; subrouter experimental. **This line suspends subrouter optimisation.** Kept: neural persistence (`topology`) and functional (function-preserving) growth.

## Literature (abstracts only, checked 2026-12-04; nothing here was re-implemented from them)
- Ibrahim et al., *Simple and Scalable Strategies to Continually Pre-train LLMs*, arXiv 2403.08763 (TMLR venue not verified from the search results): LR re-warming + re-decaying + replay can match full retraining. Used: warmup + replay baseline (arm 1); LR schedule is NOT varied (constant after warmup, as F4-01).
- Chen et al., *Lifelong Language Pretraining with Distribution-Specialized Experts* ("Lifelong-MoE"), ICML 2023, arXiv 2305.12281: grow experts, regularised pre-training, old experts/gates frozen. Used: growth by adding experts; we freeze the originals only in the growth phase, then train everything (the question is whether growth still helps once global adaptation resumes).
- Abbes et al., *Revisiting Replay and Gradient Alignment for Continual Pre-Training of LLMs*, arXiv 2508.01908, PMLR v330 (CoLLAs 2026): replay + Reptile-style gradient alignment are synergistic; small replay rates are a better use of compute than model size. Used: arm 2 (reduced replay) and the gradient-interference measurement. Reptile/alignment itself is NOT implemented.

## Data reality (stated before the run)
The frozen F3-A snapshot has **no train token the checkpoint has not already been trained on**: F3-A made 4.9 passes over the train split (`summary.json` exposure: 6.66M unique supervised positions, 26.0M of 32.7M exposures repeated). Therefore F4-02 cannot test acquisition from new data. Every adaptation/replay token is a repeated exposure relative to F3-A; inside a run we additionally split **first pass vs repeated** by stream epoch (the adaptation stream has ~37 batches per epoch, so 300 updates = 8 epochs). The only unseen text is validation, which is measured, never trained on. A claim of "new capability" is limited to held-out validation generalisation; a train-document probe per domain (16 documents each) measures memorisation (generalisation gap = validation CE - train-probe CE). New data requires an admitted corpus release (human `ReviewDecision` + frozen snapshot), which does not exist; none is fabricated.

## Arms (3 seeds 20261210-12, F3-A checkpoints, adaptation domain `programming`, same batch streams as F4-01)
| arm | protocol |
|---|---|
| g1 | global, all weights, lr 1e-4, each update = adaptation batch + one full replay batch, 300 updates. **Replicates F4-01 a4.** |
| g2 | as g1 with 25% of the replay rows (round(0.25 x 4) rows); run until its analytic training FLOPs reach arm 3's (~513 updates); the 300-update point is the equal-data comparison |
| g3 | functional growth: H1c branching (2 busiest experts, share 0.5, fixed random gate, function-preserving, as F4-01) -> 60 child-only updates (lr 3e-4, originals frozen, adaptation batches at stream index 600+) -> 300 global updates with full replay on ALL weights incl. children (lr 1e-4, fresh optimizer, warmup 20) on the same batches 0-299 as g1 |
| g4 | as g1, NO growth, run until its analytic training FLOPs reach arm 3's actual total (~321 updates): the equal-compute control of arm 3 |

Execution order g1, g3, g4, g2 (g4/g2 stop at the first update whose cumulative FLOPs >= g3's measured total; hard cap 800 updates). Not introduced: subrouter optimisation, exploration, SSA, HiRes, halting, A-GEM/Reptile, LR schedules.
Compute convention (as F4-01): analytic matmul FLOPs from real supervised tokens, child-only update 2 units, global 3 units; growth calibration forwards counted; gradient-interference probes and evaluations reported separately and never counted (same cadence in every arm). Equal data = same update count on the same batches; equal compute = cumulative analytic FLOPs; intermediate evaluations every 30 updates support both (linear interpolation, no extrapolation).

## Measurements
Per evaluation (0, every 30 updates, final): validation CE global and per domain (learning, individual forgetting/gain per domain), train-probe CE per domain, routing diagnostics, **expert utilisation by domain** (share per expert, entropy, child share, mean pairwise JS divergence between domains), cumulative ledger (first-pass vs repeated new tokens, replay tokens, supervised tokens, analytic FLOPs, seconds). Per arm: **gradient interference** every 30 global updates (cosine of the adaptation gradient with the gradient of one TRAIN batch of each replay domain; share of conflicting probes), active parameters per token (= forward matmul FLOPs / 2), total/trainable parameters, optimizer-state bytes, supervised tokens/s, wall seconds, peak CUDA memory, forward latency, gradient norms. Real cost: wall seconds per arm x plan rate, and the Modal billing report after the run (`results/billing.json`).
Definitions: learning L = CE drop on `programming`; generic gain G = mean CE drop on the 3 other domains (= -forgetting); **specific gain S = L - G** (separates "the checkpoint is under-trained, any extra training lowers every CE" from "something specific to the adapted domain").

## Hypotheses and thresholds (every seed, 3/3 seeds)
- **H0 reproduction**: g1 equals F4-01 a4: |CE diff| <= 1e-3 on every validation domain at updates 60..300. If not reproduced, no cross-experiment comparison is made and the cause is reported.
- **H1 reduced replay is viable**: at 300 updates (equal data) L(g2)/L(g1) >= 0.90 AND F(g2) - F(g1) <= 0.010. Equal-compute learning of g2 is reported, not a criterion.
- **H2 growth beats continued training of the existing capacity** (g3 vs g4, equal analytic compute, g4 >= g3 FLOPs within +2%): L(g3) - L(g4) >= 0.010, S(g3) - S(g4) >= 0.010, F(g3) - F(g4) <= 0.005, generalisation-gap increase (g3 minus g4, programming) <= 0.020, integrity criteria below.
  Verdicts: "advantage supported" iff all of H2 in 3/3 seeds; "no advantage (growth <= continued training)" iff learning gain AND specific gain <= 0 in 3/3 seeds; otherwise "not supported (mixed)". g3 vs g1 at equal data is reported, not a criterion.
- **Integrity** (all arms): function preservation at growth |logit delta| <= 1e-6; originals bit-identical after the child-only phase; every child >= 0.5% of validation tokens at every evaluation of the global phase; top-1 loads sum to 1 (1e-5); causality <= 1e-4; checkpoint round trip bit-identical + topology digest verified; step-0 CE equals the shared baseline (1e-9); F3-A checkpoints' sha256 unchanged.
- **H3 gradient interference (descriptive, no verdict)**: expectation (from the replay-alignment literature) that adaptation and replay gradients are mostly non-conflicting under g1 and that g2 shows a larger conflicting share. Reported per arm and domain.

Caveats fixed in advance: 3 seeds, one adaptation domain, one checkpoint family, repeated data only: no significance claim; if g1 and g4 both improve all domains, that is read as continued training of an under-trained model, not as acquisition.

## Cost (proposal; `infra/modal/f4_02_plan.py::budget_report`, ESTIMATES, nothing of F4-02 has run)
3 jobs, A100-80GB, region us, no retries, 600 s estimate, 1200 s timeout: expected USD 1.79, worst case 3.42 <= proposed limit USD 3.50. Cumulative proposal USD 6.00 over prior spend USD 2.30 billed (2.50 with margin). Outputs go to a NEW path of volume `nz-h1` (`rina-f4-02-<tag>/s<seed>/<arm>/`); publication to the checkpoint repo (new tag `f4-02-<tag>`) is a separate CPU job needing its own authorization.
