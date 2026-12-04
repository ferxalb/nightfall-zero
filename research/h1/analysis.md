# H1 analysis (3 seeds, F3-A checkpoints, adaptation domain `programming`)

Source: `research/h1/results/local/seed-*.log` (local Modal run 2026-12-03/04, billing ~USD 0.61). Reproduce: `python research/h1/analyze_results.py`.
No pass/fail threshold was registered for H1 beyond "reduces forgetting at matched compute", so no verdict word is claimed here.
Learning = CE drop on `programming`; forgetting = mean CE rise on the other three validation domains. Mean (sd) over 3 seeds.

| arm | lr | learning | forgetting | forgetting/learning |
| --- | --- | --- | --- | --- |
| full, 300 upd | 1e-4 | 0.310 (0.008) | 0.403 (0.022) | 1.30 |
| full, 300 upd | 3e-4 | 0.533 (0.014) | 1.168 (0.008) | 2.19 |
| full, 300 upd | 1e-3 | 0.748 (0.018) | 2.408 (0.055) | 3.22 |
| plastic, 450 upd | 1e-4 | 0.009 (0.001) | 0.002 (0.002) | 0.26 |
| plastic, 450 upd | 3e-4 | 0.019 (0.001) | 0.024 (0.013) | 1.29 |
| plastic, 450 upd | 1e-3 | 0.037 (0.001) | 0.085 (0.026) | 2.31 |

## Findings (negative ones kept)

1. Plastic-only forgets 28-175x less in absolute terms (same lr) in all 3 seeds. This is NOT evidence that localized plasticity retains knowledge better: it learns 20-34x less (same lr) (best plastic learning 0.037 is 12% of the *lowest*-lr full run's 0.310).
2. Forgetting per unit of learning is not clearly better for plastic-only: the per-lr ratios overlap (plastic 0.26-2.31, full 1.30-3.22; at lr 1e-3 2.31 vs 3.22). The two arms never reach the same learning level, so forgetting at EQUAL learning is untested, not shown.
3. Plastic-only learning rises monotonically with lr (0.009 -> 0.019 -> 0.037 for 3.3x steps) and no arm saturated: the rank-16 plastic path is under-trained or lr-limited; there is no evidence that rank is the binding constraint.
4. Expert growth: new experts take effectively no traffic at offset 0 (mean load 2e-6..1.3e-4 over 3 seeds). All registered probation levels are <= 0, so they could only lower load; the experiment could not have shown activation. Offset-0 CE delta (0.0034-0.0046) with ~0 load comes from the new logits entering the softmax denominator (gate weights of old experts shrink).
5. Rank growth 16 -> 32 on the trained model is bit-identical (max logit diff 0.0) with moments carried (3/3 seeds). Mechanism gate passed; benefit untested.
6. `summary_equal_exposure` in the result JSON labels plastic at step 300 of 450 updates (exposure-equal, not compute-matched); use `summary_matched_compute` for the matched-compute plastic numbers (used above).

## Cause of finding 4 (from code, not yet tested)

`grow_experts` gives new experts a zero router row (logit 0) and the model routes top-1 (`foundation.py`: `p.max(-1)`). Trained routers produce a positive winning logit for almost every token, so a logit-0 expert never wins, receives no gradient, and cannot learn (starvation). Under `set_plastic_only` the router and the new experts' stable weights are also frozen, so a plastic-only run could not train them even if they were selected.
