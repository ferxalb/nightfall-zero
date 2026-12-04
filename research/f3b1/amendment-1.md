# F3-B1 amendment 1 — reduced initial experiment (PRE-EXECUTION; nothing launched; draft, unsigned)

Date 2026-12-04. Amends `protocol.md` before any F3-B1 execution. The five-arm implementation, design (`f3b1_design.py`), matching rules and two-pass new-data bound are unchanged; only what runs changes.

**Question.** Does introducing new human-authored data improve continued learning relative to historical-data replay alone? No claim about continuation versus fresh initialization is made or tested.

**Runs.** C-mix (new + old pool) and C-old (old pool only, exposure-matched in actual supervised positions), seeds 20261210–12, plus the registered nucleus-sampling diagnostic (`research/f3b/sampling-protocol.md`, unchanged). **Deferred, not deleted:** F-short, F-spread, F-restart (designed and configured, never executed; revisit only after this result). Exposure matching, the ≤2-pass bound on new data and every gate in `protocol.md` §§1–6 stay as written.

**Code binding.** `infra/modal/f3b1_plan.py::ACTIVE_ARMS = ("c-mix", "c-old")`; the GPU job loops only over those arms; job plan `f3b1-gpu-train-two-arms-seed-<seed>` (est 900 s, timeout 1500 s, internal deadline 1300 s). Authorization drafts regenerated; plan digests changed, so any earlier digest is void.

**Cost (infra/modal/f3b1_plan.py::budget_report, upper-bound basis; NOT final).** Basis: measured F3-A 138.8–188.7 s per 1,000 updates, ≤2,000 updates per arm, setup 240 s, sampling stage unmeasured.

| stage | expected | worst case (all timeouts) | limit |
|---|---|---|---|
| preflight (CPU) | USD 0.08 | USD 0.16 | 0.50 |
| 3 × train (2 arms) + sampling | USD 4.20 | USD 6.65 | 10.00 |

Previous five-arm plan: 6.11 / 9.38. **Final figures must be recomputed after the frozen F3-B snapshot exists** (the update count depends on `N_new`, currently 0 admitted); the preflight does this and the owner signs the recomputed digests. No paid job runs before then.
