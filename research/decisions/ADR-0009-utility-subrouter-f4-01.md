# ADR-0009: Utility-guided subrouter (F4-01) — adopt persistence, keep the subrouter experimental

Date 2026-12-04. Evidence: `research/f4/analysis.md` (3 seeds, one domain, F3-A checkpoints; pre-registered criteria).

1. **Adopt** topology persistence (`rina.architecture.topology`): any checkpoint of a grown/branched model must be saved with `branched_checkpoint_state` (round trip bit-identical on GPU in all 21 arm checkpoints).
2. **Keep experimental** the utility subrouter (`rina.architecture.subrouter`) and the exploration hook: both registered candidates missed the 2x learning criterion (1.31-1.49x); the subrouter did beat the random gate on learning and forgetting in 3/3 seeds.
3. **Do not claim** a plasticity gain over replay: global adaptation with replay learned 4.9-6.8x more with negative forgetting (at 2.6x analytic FLOPs).
4. Default branching for retention-safe adaptation may use the learned gate, but nothing here supports changing the Genesis default learning path.
5. Next steps are not scheduled; any further experiment (e.g. A-GEM projection, loss-free bias, compute-matched replay, more domains) needs its own pre-registration and authorization.
