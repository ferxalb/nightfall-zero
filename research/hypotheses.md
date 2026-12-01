# Hypotheses (all untested; defined on the canonical Foundation, `research/architecture.md`)

H1: localized plasticity reduces forgetting at matched compute — **not testable in F1** (no separate plastic schedule exists; the path is jointly trained).
H2: compositional routing improves held-out transfer — **not testable** ("compositional" is undefined for top-1 expert routing; define before use).
H3: consolidated learning maintains adaptation over repeated phases — **not testable** (no consolidation mechanism).

F1 comparisons (pre-registered in `foundation/experimental-protocol.md`, blocked on an approved corpus): T1 `interleaved` vs `single` temporal schedule (D1); T2 multiscale vs default gate initialisation (D2). Both: matched tokens and, separately, matched measured compute; >=3 paired seeds; uncertainty, measured FLOPs and wall time reported; thresholds fixed before running.
