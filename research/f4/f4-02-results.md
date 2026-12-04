# F4-00-R canonical validation and F4-02: results (2026-12-04)

GitHub Actions run 47351586953 (commit 09fb5e0), code tree `891c25aa26d0`, owner-approved authorizations in `research/f4/LAUNCH`.
Primary evidence: `research/f4/results/ci-47351586953/`, `research/f4/results/{cpu_test_suite,gpu_growth_integrity}-891c25aa26d0-*.json`,
`research/f4/results-f4-02/` (fetched by run 47358240395; no checkpoints), judge output `research/f4/results-f4-02/analysis.out`.

## Gates

| Step | Result |
|---|---|
| 1 CPU suite (pinned image, torch 2.15.0+cu132, Python 3.11.18, gVisor x86_64, 2 vCPU, MKL 2024.2, AVX2, MKL_CBWR unset) | **1009 passed, 0 failed, 2 skipped** (declared env skips: no `git` in image); 0 problems; 5,575,944 params |
| 2 F4-01 checkpoint publication | **21/21 verified** (hub LFS sha256 = local sha256); protected F3-A checkpoints unchanged; hub commit `49f24859` in `ferxalb/nightfall-zero-checkpoints` |
| 3 A100 growth-integrity gate (NVIDIA A100-SXM4-80GB, CUDA 13.2, driver 620.70.06, deterministic, TF32 off) | **120/120 cases bit-identical** (4 backends x 3 seeds x 5 growths x tiny+canonical); 7/7 ExpertPlan cache and rank-segment checks |
| 4 F4-02, 3 seeds x 4 arms, A100-80GB | completed; wall 604 / 570 / 536 s; F3-A checkpoints unchanged in every seed |

## F4-02 verdict (pre-registered judge, thresholds digest `ff16ad24…` = the signed one)

- **Reproduction: reproduced.** g1 reproduces F4-01 a4 exactly (max |dCE| = 0.0 at every eval step, all 3 seeds).
- **Reduced replay: not viable.** g2 (1/4 replay) learns about 1.25x more than g1 (ratio criterion met), but forgetting rises by
  0.084 to 0.094 nats (forgetting criterion failed, 3/3 seeds).
- **Growth: not supported (mixed).** Growth-then-global (g3) vs no-growth at matched FLOPs (g4, ratio 1.0008):
  learning gain -0.0022 / -0.0036 / -0.0015 and specific gain -0.010 / +0.0003 / +0.0028. Learning and specific criteria fail in 3/3 seeds.
  Forgetting and memorisation criteria pass. At equal data, g3 learns slightly more than g1 (0.233 vs 0.223 for seed 20261210), but
  that comparison is not compute-matched and is not the pre-registered test.

| arm (mean of 3 seeds) | updates | learning | forgetting |
|---|---|---|---|
| g1 replay full | 300 | 0.218 | -0.033 |
| g2 replay 1/4 | 514 | 0.388 | +0.066 |
| g3 grow then global | 360 | 0.227 | -0.034 |
| g4 global, no growth, matched | 321 | 0.229 | -0.034 |

Negative result kept as is: inert-then-trained expert growth gives no measurable benefit over spending the same compute on the existing capacity.

## Billing (Modal `billing report --for today`, read at 14:48 UTC; may lag)

| Scope | USD |
|---|---|
| F4-02 (3 apps) | 1.4515 (limit 3.50) |
| This run's CPU suite + A100 gate + publication | 0.0071 + 0.0291 + 0.0237 |
| H1 -> F4 campaign cumulative | **3.8179** (limit 7.00) |
| NIGHTFALL ZERO global, December (Dec 1-3: 2.1217, plus today) | ~5.94, reported only |

The F4-02 checkpoints (12 arm directories) are on Modal volume `nz-h1` at `rina-f4-02-20261204/`. Publishing them to the
checkpoint repository is a separate CPU job and has not been run.

Analysis-loader fix: `analyze_f4_02.py` now merges `f4-02-job.json`, where the Modal wrapper writes `f3a_checkpoint_unchanged`.
The criteria module was not changed.
