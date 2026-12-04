# ADR-0010: Elastic continual learning (F4-02) — design decisions (before the run)

Date 2026-12-04. Status: proposed; the run is not authorized yet. Pre-registration: `research/f4/f4-02-preregistration.md`.

1. Subrouter optimisation is suspended (ADR-0009 kept as is). Neural persistence and function-preserving growth remain the structural primitives.
2. The question is growth vs continued training of existing capacity at equal analytic compute, not growth vs replay: arms g3 (grow, then global + replay) and g4 (no growth, matched FLOPs) differ only in growth; g1 reproduces F4-01 a4; g2 reduces replay to 25%.
3. The frozen F3-A snapshot contains no data the checkpoint has not trained on (4.9 passes). F4-02 therefore cannot show acquisition from new data; "new capability" is only testable as held-out validation generalisation net of generic gain (S = L - G) and net of memorisation (train-probe gap). Any statement beyond that needs an admitted corpus release.
4. Mechanisms not introduced: SSA, HiRes, halting, exploration, A-GEM/Reptile, LR schedules.
5. Outcome is recorded in `research/f4/` whatever it is; negative results are kept. This ADR is amended with the verdict after the run.
