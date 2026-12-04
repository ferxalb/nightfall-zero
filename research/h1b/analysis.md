# H1b results (3 seeds, local Modal run 2026-12-04)

Design, limits and authorization: `research/h1b/authorization.json` (H1b USD 2.00 inside the USD 4.50 cumulative limit). Logs: `research/h1b/results/seed-*.log`; reproduce the tables with `python research/h1b/analyze_results.py` (output in `results/analysis-output.txt`).
Control for the rank arms is the H1 plastic arm (rank 16, lr 1e-3, same seeds, checkpoints and batch stream), read from `research/h1/results/local`, NOT re-run. Check: the growth arm equals the control to 4 decimals at step 150, before its first growth (learning 0.0185 and forgetting 0.0257 in both), so the paired runs are reproducible.
No pass/fail thresholds were registered; none is claimed. Mean (sd) over 3 seeds; learning = CE drop on `programming`, forgetting = mean CE rise on the other 3 validation domains.

## Rank arms (plastic-only, 450 updates; F/L = forgetting per unit of learning)
| arm | learning @450 | forgetting @450 | F/L | paired learning gain vs control (3 seeds) | wall s |
|---|---|---|---|---|---|
| H1 control, rank 16, lr 1e-3 | 0.0371 (0.0012) | 0.0852 (0.0256) | 2.31 | - | 35.4 |
| growth 16->32 (@150)->64 (@300), lr 1e-3 | 0.0515 (0.0018) | 0.1111 (0.0290) | 2.17 | +0.0155 / +0.0131 / +0.0146 | 36.5 |
| fixed rank 64, lr 1e-3 | 0.0649 (0.0026) | 0.1523 (0.0345) | 2.36 | +0.0281 / +0.0261 / +0.0292 | 34.8 |
| rank 16, lr 3e-3 | 0.0519 (0.0016) | 0.1452 (0.0368) | 2.81 | +0.0161 / +0.0137 / +0.0147 | 35.1 |

## Findings (negative ones kept)
1. Rank is a binding constraint, and more binding than lr: rank x4 gives +0.028 learning, lr x3 gives +0.015, consistent in all 3 seeds. This revises the H1 reading ("lr-limited, no evidence rank binds").
2. Growth recovers 52% of the fixed-64 learning gain (0.0144 of 0.0278 at 450, from three seeds' means) and is function-preserving at each growth (learning at 150 identical to control). Growing late costs the learning that rank 64 would have made earlier; no trigger rule was tested (growth steps were fixed in advance).
3. NEGATIVE: more learning brought proportionally more forgetting. F/L does not improve (growth 2.17, fixed-64 2.36, control 2.31); lr 3e-3 is worse (2.81). Growth gives at most a small F/L change (2.17 vs 2.31) that is within the seed spread (control sd of forgetting 0.026); not claimed as an effect.
4. NEGATIVE: the best plastic learning, 0.065, is still about 21% of the lowest-lr full-weight arm (0.31, H1). Rank growth does not close the gap to full-weight learning at these settings.
5. Compute: the rank arms cost the same measured wall time (34.8-36.5 s vs 35.4 s per 450 updates on an A100-80GB); the analytic compute units do not include rank cost and were not changed. Per-seed job cost was ~USD 0.11 (billing-report total for the three seeds ~USD 0.33).

## Expert activation (evaluation only; clones are NOT trained)
Method: the 2 busiest experts on 4 adaptation-domain TRAIN batches (262,144 router tokens) are cloned (identical weights); each clone's router row = donor row + a fixed random direction of 25% of its norm; a logit offset is bisected so the clone wins the target share of those train tokens. No validation or test data is used to choose anything.

| target (train tokens) | calibration load (train) | validation load per clone, 3 seeds (min-max) | donor load after (was 0.15-0.22 on train) | CE delta (validation) |
|---|---|---|---|---|
| 5% | 0.050 (exact, all) | 0.022-0.059 | 0.083-0.12 | +0.0125 to +0.0130 |
| 10% | 0.100 (exact, all) | 0.045-0.107 | 0.058-0.099 | +0.0130 to +0.0139 |

Findings:
6. The starvation is solved at the routing level: load went from 2e-6..1.3e-4 (H1) to 2-11% per clone, and is controllable. The cause was confirmed by effect: an exact-copy or zero router row never wins (top-1, ties go to the first index); a split row plus calibrated offset does.
7. Validation load is below the train target because calibration used only the adaptation domain and validation spans all four domains (the clones win mostly programming-like tokens). Not tuned afterwards.
8. NEGATIVE: activation is not free. Every domain gets worse (+0.009 to +0.022 CE) while the clones are untrained copies, because routing share moves between identical experts and the softmax gate weights change. The perturbation (~0.013) is about a quarter to a third of the plastic learning measured above (0.037-0.065). Whether training the activated clones recovers this or adds learning was NOT tested; activation alone is not shown to be useful.

## What is not established
- Any benefit of trained, activated clones (needs a training experiment; not run).
- An adaptive growth trigger (only a fixed schedule was run), and ranks above 64.
- Anything beyond the `programming` adaptation domain, one checkpoint family and 3 seeds.
