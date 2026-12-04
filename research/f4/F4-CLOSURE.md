# F4 closure: F4-00-R and F4-02 (2026-12-04)

**Status: closed.** Evidence: `research/f4/f4-02-results.md`, `research/f4/results/ci-47351586953/`,
`research/f4/results/{cpu_test_suite,gpu_growth_integrity}-891c25aa26d0-*.json`, `research/f4/results-f4-02/`.

## F4-00-R: functional growth integrity — closed, passed

- **Root cause.** The inert growth bug came from the FP32 GEMM reduction depending on the matrix shape (`growth-integrity/ROOT-CAUSE.md`).
- **Fix.** ExpertPlan (registered / routable / executable experts) plus rank segments.
- **Canonical validation** (pinned image, code tree `891c25aa26d0`):
  - CPU suite: 1009 passed, 0 failed.
  - A100-80GB gate: 120/120 cases bit-identical, 7/7 plan-cache and rank-segment checks.
- **Historical checkpoints.** The 21 F4-01 checkpoints were published and verified on the hub (tag `f4-01-20261204`, commit `49f24859`).
  The protected F3-A checkpoints are unchanged.

## F4-02: elastic continual learning — closed, negative result kept

Pre-registered judge, thresholds digest `ff16ad24…`, 3 seeds:
- **Reproduction:** reproduced.
- **Reduced replay:** not viable (forgetting +0.08 to +0.09 nats).
- **Growth:** not supported at matched compute (learning −0.002 to −0.004).

Billed USD 1.45 for F4-02. The H1 → F4 campaign total is USD 3.82 of its USD 7.00 limit.

The 12 F4-02 checkpoints are on volume `nz-h1` (`rina-f4-02-20261204/`). Their publication is prepared but **not run**: it needs
its own owner authorization.
- Plan: `infra/modal/f4_02_publish_plan.py`. Job: `infra/modal/f4_02_publish.py`.
- Unsigned draft: `research/f4/f4-02-publish-authorization.draft.json`, made by `make_f4_02_publish_draft.py`.
- New tag `f4-02-20261204`. The 3 F3-A and 21 F4-01 hub checkpoints are verified unchanged before and after.
- Expected cost USD 0.021, worst case 0.063 (CPU).
- Re-checked 2026-12-04 (F5 amendment session): the draft still binds the current plan digest, checkpoint manifest and job
  sources, and `require_approval` refuses it unsigned.
- Launch route, independent of every other job: the owner signs a copy of the draft and names it in
  `research/f4/LAUNCH-F4-02-PUBLISH` as `{"publish": "<path>"}`. That push runs `.github/workflows/f4-02-publish.yml`, which
  verifies the approval locally first, then publishes and keeps the evidence. Nothing is signed or launched.

## Consolidated (kept, maintained)

The following stay as supported capabilities, covered by the canonical suite and the A100 gate:
- ExpertPlan;
- function-preserving expert growth and depth-1 branching;
- plastic rank segments;
- topology persistence and the append-only checkpoint history;
- the authorization and evidence chain.

## Suspended

New expert-expansion experiments on F3-A (growth, branching, subrouters, replay ratios) are **suspended**. The F3-A
snapshot holds nothing the F3-A checkpoints have not already trained on, and growth gave no measurable benefit at matched
compute. Resuming needs new admitted data and a new pre-registration. The code is not removed.
