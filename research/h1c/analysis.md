# H1c results (3 seeds, Modal run 2026-12-04, A100-80GB, us)

Authorization: `research/h1c/authorization.json` (USD 2.00 additional, owner session authorization). Logs `results/seed-*.log`, tables `python research/h1c/analyze_results.py` (output `results/analysis-output.txt`). Billing report `results/billing.json`: H1c = USD 0.352 for the three jobs (report may lag); measured job wall 136-143 s each (estimate was 300 s). Seed 20261211 first hit a Modal app-create rate limit before starting (no job, no cost) and was relaunched once.
Controls are H1/H1b evidence (same checkpoints, batch stream, seeds), not re-run. No pass/fail thresholds were registered; none is claimed. Mean (sd) over 3 seeds; learning = CE drop on `programming`; forgetting = mean CE rise on the other 3 validation domains; F/L = forgetting per unit of learning (mean of per-seed ratios).

## Integrity (all 12 runs)
Function preservation: max |logit delta| at every branching = 0.0 exactly (CE delta <= 4e-11, only on the depth-3 arm); every original tensor, router rows included, bit-identical after training (`frozen_unchanged` true); F3-A checkpoints unchanged in all jobs. The child receives 5-8% of validation tokens at depth 1 (calibrated 50% of the parent's train tokens; the parents hold roughly 10-15%), 0.8-1.8% at the depth-3 leaf.

## Results
| arm | learning | forgetting | F/L | control (same step) | control learning | control forgetting | control F/L |
|---|---|---|---|---|---|---|---|
| child plastic-only d1, lr 1e-3 @450 | 0.0087 (0.0014) | 0.0123 (0.0066) | 1.37 | H1 plastic r16 lr 1e-3 | 0.0371 | 0.0852 | 2.31 |
| child full d1, lr 1e-4 @300 | 0.0178 (0.0012) | 0.0083 (0.0027) | 0.48 | H1 full lr 1e-4 | 0.3097 | 0.4026 | 1.30 |
| child full d1, lr 3e-4 @300 | 0.0323 (0.0032) | 0.0268 (0.0079) | 0.85 | H1 full lr 3e-4 | 0.5329 | 1.1681 | 2.19 |
| child full d3 (branch @0/100/200), lr 3e-4 @300 | 0.0241 (0.0027) | 0.0132 (0.0048) | 0.57 | child full d1 lr 3e-4 | 0.0323 | 0.0268 | 0.85 |

## Findings (negative ones kept)
1. Retention: child-only training removes most forgetting. At equal lr and steps forgetting is 0.008-0.027 versus 0.40-1.17 for H1 full-weight training (-0.37 to -1.15 in all 3 seeds), and 0.027 versus 0.085 for the H1 plastic control at similar learning (0.032 vs 0.037). F/L is lower in every comparison (0.48-1.37 vs 1.30-2.31), unlike the rank growth of H1b (F/L 2.17-2.81, no improvement).
2. NEGATIVE: learning collapses with it. Child-only learning is 0.009-0.032: 6-8% of H1 full-weight learning at the same lr (0.31, 0.53), and for plastic-only it is 0.0087 against 0.0371 (-0.028 in every seed), below even the H1 plastic control. The better F/L comes mostly from a much smaller numerator and denominator; it is not a better learner. The best learning at similar forgetting (0.032 at 0.027) only roughly matches the H1 plastic control's learning at a third of its forgetting; that single comparison is a hint, not a result with a registered threshold.
3. Forgetting is not zero although the parent is frozen: tokens of other domains also reach the child through the fixed random gate (0.008 at lr 1e-4).
4. NEGATIVE: recursion hurts. Depth 3 gives less learning than depth 1 (-0.0085/-0.0085/-0.0076, all 3 seeds) and less forgetting (-0.011 to -0.017); the newest leaf holds under 2% of the traffic, so it trains on little. Recursive branching did not improve learning or retention-per-learning beyond what a single child gives.
5. Compute: child-only arms cost 25-38 s per arm (H1b plastic arms 35 s), no cost benefit shown.

## Not established
Whether a larger child share, more branched experts, a learned gate, or a gate aimed at the adaptation domain recovers learning (only share 0.5 of 2 experts with a fixed random hyperplane, one domain, one checkpoint family, 3 seeds were run). Not run, per instruction: any further experiment.

## Recommendation for RiNA Genesis (owner decides)
- ADOPT as the growth primitive: function-preserving branching (frozen parent, router untouched, clone child). Exactness (0.0 logit delta) and frozen originals were measured on all 12 runs, and it is the only mechanism so far with a large retention effect.
- ADOPT with a limit: child-only training as the retention-safe mode. Treat it as protective, not as the learning engine: its learning is small.
- DO NOT adopt: recursive branching beyond depth 1 (measured worse); router-row activation of untrained clones (H1b: every domain worse); rank growth as a stability tool (H1b: more learning, no F/L change; keep only as a plasticity option).
- Keep full-weight adaptation off for retained domains (H1: F/L 1.3-2.2 with very large absolute forgetting).
- Open design question for the owner before any new experiment: traffic share and gating, since the child's traffic share bounds its learning.

## Erratum (2026-12-04, found at series closure; original text above is kept)
Finding 1 says F/L is lower "in every comparison". That holds against the same-lr controls only. At matched learning the plastic-only child (learning 0.0087, forgetting 0.0123, F/L 1.37) is worse than the H1 plastic arm at lr 1e-4 (learning 0.009, forgetting 0.002, F/L 0.26). The full-weight child was better than the plastic arm at matched learning (0.0083 vs 0.024 at ~0.018; 0.027 vs 0.085 at ~0.032-0.037). These matched-learning readings are post-hoc from existing tables. See `research/h1/SERIES-CLOSURE.md`.
