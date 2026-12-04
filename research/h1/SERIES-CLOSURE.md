# H1 research series: closure (H1, H1b, H1c) — 2026-12-04

Status: **closed.** No H1d and no further paid experiment is launched or planned by this document. Evidence stays in `research/h1/`, `research/h1b/`, `research/h1c/` (analyses, logs, signed authorizations, billing). Nothing here is a new measurement; every number is read from those analyses. No pass/fail thresholds were registered in any of the three experiments, so no experiment is declared passed or failed; effects are reported as measured.

Scope of everything below: F3-A checkpoints (3 seeds), one adaptation domain (`programming`), 3 other validation domains, one checkpoint family, one adaptation recipe. Learning = CE drop on `programming`; forgetting = mean CE rise on the other three domains; F/L = forgetting per unit of learning. Total paid cost: H1 ~USD 0.62, H1b ~USD 0.33, H1c USD 0.352 (billing reports; may lag).

## What was established (positive, bounded)
1. Function-preserving rank growth 16->32 is exact (max logit diff 0.0, moments carried, 3/3 seeds) (H1); growth 16->32->64 recovers 52% of the fixed-rank-64 learning gain (H1b).
2. Function-preserving expert branching is exact: max |logit delta| = 0.0 at every branching in all 12 H1c runs, router untouched, every original tensor bit-identical after child-only training (H1c).
3. Training only a child removes most forgetting at equal lr and steps: 0.008-0.027 versus 0.40-1.17 for full-weight training (H1c); at similar learning the full-weight child forgot 0.027 against 0.085 for the H1 plastic arm (0.032 vs 0.037 learning), and 0.0083 against 0.024 at ~0.018 learning (child full lr 1e-4 vs plastic lr 3e-4).

## Measured limitations and ALL negative results (kept)
- H1-1: plastic-only forgets 28-175x less in absolute terms only because it learns 20-34x less; best plastic learning (0.037) is 12% of the lowest-lr full run (0.310). Not evidence that localization retains better.
- H1-2: F/L of plastic vs full overlaps (0.26-2.31 vs 1.30-3.22); the arms never reach equal learning, so forgetting at equal learning was untested in H1.
- H1-3: H1 read plastic learning as lr-limited with no evidence rank binds. REVISED by H1b: rank binds more than lr (x4 rank +0.028; x3 lr +0.015).
- H1-4: grown experts with a zero router row received no traffic (load 2e-6..1.3e-4); the registered probation levels could not have shown activation; cause: top-1 router never picks a logit-0 row (starvation).
- H1b-3: more learning brought proportionally more forgetting; F/L does not improve (growth 2.17, fixed-64 2.36, control 2.31, lr 3e-3 2.81).
- H1b-4: best plastic learning 0.065 is ~21% of the lowest-lr full-weight arm; rank growth does not close the gap to full-weight learning.
- H1b-8: activating untrained cloned experts by router-row splitting made every domain worse (+0.009 to +0.022 CE); no benefit of trained, activated clones was shown. Superseded in design by H1c branching, which leaves the router alone.
- H1c-2: child-only learning is 6-8% of full-weight learning at the same lr (0.009-0.032 vs 0.31-0.53); the better F/L partly reflects a smaller numerator and denominator. The plastic-only child (0.0087) is below even the H1 plastic control (0.0371) in every seed.
- H1c-erratum (found at closure, from H1 data): at matched learning the plastic-only child is NOT better than H1 plastic-only. H1 plastic lr 1e-4: learning 0.009, forgetting 0.002 (F/L 0.26); child plastic-only: learning 0.0087, forgetting 0.0123 (F/L 1.37). The H1c claim "F/L lower in every comparison" holds only against the same-lr controls, not against this matched-learning one. The full-weight child is the arm that beat the plastic arm at matched learning (two comparisons above).
- H1c-4: recursion hurt: depth 3 learns less than depth 1 (-0.0085/-0.0085/-0.0076, all seeds) and forgets less; the newest leaf holds <2% of traffic (child share at depth 1: 5-8% of validation tokens).
- H1c-3: forgetting is not zero with a frozen parent: other domains' tokens reach the child through the fixed random gate.
- Compute: no wall-time benefit anywhere (plastic and child arms 25-38 s per arm, same as the control).
- Mechanism comparisons were made against controls with different step counts or capacities; "matched learning" comparisons above are post-hoc readings of existing tables, not designed matches.
- Not established: gate design (learned or domain-aimed), child share other than 0.5, more than 2 branched experts, domains beyond `programming`, any checkpoint family other than F3-A, any adaptive growth trigger, ranks above 64, repeated phases (H3).
- Process notes: torch tests cannot run on the owner's Mac (no torch>=2.5 wheel); two older tests (`test_growth` exact inertness, `test_h1` end-to-end) were observed failing on some GitHub runners at the commit before H1c as well (3/3 control runs). They were not fixed and CI is no longer used; re-check them on a Linux/arm64 environment.

## Consolidation into RiNA Genesis (see ADR-0008, `research/architecture.md` §10)
| mechanism | status |
|---|---|
| function-preserving expert branching (parent frozen, router untouched, clone child) | **adopted** (`growth.branch_expert`, depth 1) |
| localized adaptation: train only the new child (full-weight child preferred; plastic-only child not preferred) and/or `set_plastic_only` | **adopted** as the retention-safe mode; it is protective, not the learning engine |
| rank growth (`grow_rank`) | **adopted as optional** plasticity tool; no stability benefit shown |
| recursive branching (depth > 1) | **experimental**: needs `allow_recursion=True`; measured worse |
| router-row activation of untrained clones; unconstrained full-weight adaptation on retained domains | **rejected** (measured harm) |
