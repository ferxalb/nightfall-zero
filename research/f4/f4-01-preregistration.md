# F4-01: utility-guided elastic MoE — pre-registration (2026-12-04)

Status: **EXECUTED 2026-12-04 under `authorization.json` (3 seeds x 7 arms). Verdict: a2 and a3 criteria NOT met (learning 1.31-1.49x, required 2.0x). Results: `analysis.md`.** (Original pre-launch text follows, unchanged.) Thresholds below are fixed before any training and bound by `rina.training.f4_01_criteria.thresholds_digest()` (the owner's authorization must carry it).

## Question
Does a gate trained on the counterfactual utility of the child (instead of a fixed random hyperplane) let a branched expert learn more of a new domain without exceeding H1c's forgetting? H1c's established limit: child-only learning is small (0.032 CE at lr 3e-4) because the child sees 5-8% of tokens, selected at random (`research/h1/SERIES-CLOSURE.md`).

## Mechanisms (all in code, all tested on CPU)
1. **Persistence** (`rina.architecture.topology`): grown rank, appended experts, router offsets and branch tables saved beside the weights with a sha256 digest; rebuild on a base-architecture model; checkpoint round trip bit-identical (tests). Closes gap 1 of `research/genesis-next-phase.md`.
2. **Utility subrouter** (`rina.architecture.subrouter`): same hard causal top-1 gate form `z.w+b>0` as H1c, refit from `delta(x) = CE_parent(x) - CE_child(x)` measured on TRAIN tokens by two forced no-grad forwards (`Foundation.branch_force`). Router rows, probabilities, offsets untouched; incorporating a child and any gate update while the child is a clone preserve the function exactly (tests). `delta` is a model-level, per-position estimate (later loops/positions read the changed token), not an isolated causal effect.
3. **Controlled exploration** (arm 3 only): training-only, 10% of gate-kept-on-parent tokens sent to the child, linear to 0 at update 150; eval/inference is the pure gate (tested). Chosen over Loss-Free-style bias control because it needs no new state; the bias controller is a separate future ablation.
4. **Replay control** (arm 4): global full-weight adaptation, each update = adaptation batch + one replay batch of TRAIN tokens of the other domains.

Retention mechanisms researched (sources checked 2026-12-04, abstracts only): Lifelong-MoE (Chen et al., ICML 2023, arXiv 2305.12281: add experts, freeze old experts and gates), GEM (Lopez-Paz & Ranzato, NeurIPS 2017, arXiv 1706.08840: project gradients so loss on stored episodes does not rise), Auxiliary-Loss-Free Load Balancing (Wang et al., 2024, arXiv 2408.15664: per-expert routing bias from recent load, no balance-loss gradient). Per instruction they are NOT combined: arm 4 tests replay alone, arm 3 exploration alone. GEM/A-GEM projection and a loss-free bias controller are deferred as independent ablations (not implemented).

## Design
Same F3-A checkpoints, seeds 20261210-12, adaptation domain `programming`, 300 updates, same adaptation batch stream as H1c, AdamW/clip/warmup as H1c; 2 busiest experts branched at share 0.5 (identical initial gate in arms 1-3).

| arm | what | lr |
|---|---|---|
| a1 | H1c branching, fixed gate (primary control) | 3e-4 |
| a1b | same (extends control's learning range) | 1e-3 |
| a2 / a2b | learned subrouter, refit before updates 50,100,150,200,250 | 3e-4 / 1e-3 |
| a3 / a3b | a2 + exploration | 3e-4 / 1e-3 |
| a4 | global full-weight + replay | 1e-4 |

Probes (arms 2-3): 2 adaptation TRAIN batches (just trained on) + 2 replay-domain TRAIN batches (stream index >= 300, disjoint from arm 4), last 3 probes pooled. Probe batches receive no weight gradient but ARE additional train-token exposure; reported. Held constant: new-data exposure, updates, batch, optimizer. Not constant (reported): probe forwards/FLOPs (arms 2-3), replay tokens (arm 4), lr of b-arms and a4.

## Measurements
Learning, forgetting per domain at 60/120/180/240/300; router entropy, load entropy, expert traffic, child load and share of parent traffic; gradient norms (mean/max/p95/clipped share); supervised tokens/s (train loop, and including probes); analytic FLOPs (convention: forward matmuls, train = 2x forward child-only, 3x global, the H1 units; probe = forward only); forward latency and CUDA peak memory; parameter and optimizer-state bytes. Frontier: forgetting at 5 equally spaced learning levels over the overlap with the control curve (linear interpolation, no extrapolation).

## Pre-registered criteria (every seed, 3 seeds; candidates a2 and a3 separately)
1. Learning at update 300 >= 2.0x a1 learning (same seed).
2. Forgetting (mean CE rise on the 3 other validation domains) <= a1 forgetting (same seed).
3. Function preservation at incorporation: max |logit delta| <= 1e-6; every original tensor bit-identical after training.
4. No permanently inactive new expert: every child holds >= 0.5% of validation tokens at every evaluation from update 100.
5. Top-1 (loads sum to 1 +- 1e-5), causality (logit diff <= 1e-4 after altering later tokens), evaluation deterministic with exploration armed.
6. Integrity/persistence: checkpoint round trip bit-identical, topology digest verified, step-0 CE equals baseline (1e-9), F3-A checkpoint sha256 unchanged.
Verdict "criteria met" requires all of the above in 3/3 seeds; otherwise the arm is reported "NOT met" with the failing criteria (`judge`). Frontier results (a2b/a3b vs a1+a1b and vs a4) are reported, not part of the verdict. No significance claim: 3 seeds, one domain, one checkpoint family.

## Cost (proposal, `infra/modal/f4_01_plan.py::budget_report`)
3 jobs, A100-80GB, region us, no retries, 480 s ESTIMATE (not measured; H1c measured 136-143 s for 4 arms), timeout 900 s: expected USD 1.46, worst case 2.61 <= proposed limit 3.00; cumulative proposal 5.00 over prior spend of about 1.31 (H1 0.62, H1b ~0.33, H1c 0.352). Checkpoints are written to a NEW path of volume `nz-h1`; publishing to the private HF checkpoint repo (new path + tag per version, sha256 verified, `protected.json`) is a separate CPU job needing its own plan and authorization. Historical F3-A checkpoints are read-only and verified unchanged before/after (`protected.json`).

## Validation run so far (CPU, this Mac, test-only tensors; torch 2.2.2 with a local RMSNorm shim because the pinned torch has no Intel-Mac wheel — NOT the project's pinned environment)
See `research/f4/validation.md`.
