# Hypotheses (all untested; defined on the canonical Foundation, `research/architecture.md`)

H1: localized plasticity reduces forgetting at matched compute — **not testable in F1** (no separate plastic schedule exists; the path is jointly trained).
H2: compositional routing improves held-out transfer — **not testable** ("compositional" is undefined for top-1 expert routing; define before use).
H3: consolidated learning maintains adaptation over repeated phases — **not testable** (no consolidation mechanism).

F1 comparisons (pre-registered in `foundation/experimental-protocol.md`, blocked on an approved corpus): T1 `interleaved` vs `single` temporal schedule (D1); T2 multiscale vs default gate initialisation (D2). Both: matched tokens and, separately, matched measured compute; >=3 paired seeds; uncertainty, measured FLOPs and wall time reported; thresholds fixed before running.

Future experimental extensions (not F1 changes; owner approval + pre-registered matched-compute protocol + >=3 paired seeds each; sources in `evidence/registry.md` §OPT, analysis in `foundation/optimization.md` §6): **E-MixerLoop** run the expert bank once while the temporal mixer loops (compute allocation; relates to D1/T1); **E-Integral** slow integral memory state per head (timescale separation; touches H1/H3 only once a plastic/consolidation schedule exists); **E-LoopMemory** loop 2 reads loop-1 state (state-based analogue of MoLT's KV reuse, which needs attention RINA does not have).

Added 2026-12-03 (sources verified, `evidence/registry.md` §OPT; analysis `foundation/acceptance.md` §5; same conditions as above, none approved or implemented): **E-HiNorm** RMSNorm on the residual between loops (HiRes control); **E-MoA** one-sided token-adaptive activation mixture inside each expert (param count changes, overhead to be measured first); **E-Recycler** only as a matched-compute comparison (its training needs ≈2× passes). **Diagnostic, not a mechanism:** once training exists, track dead units, weight norm and effective rank per expert (Dohare et al. 2024; relates to H1/H3).
