# OPT-05 final GPU acceptance — stopped at preflight

Source digest matches the CPU-accepted 9522ad360ebc1ada3f5b8cceb007bb3731850a3621df473104ee4b868fa1328b (85 files). All three full plan digests match the prepared definitions; see preflight.json. Separate conditional approval files were generated outside Git. No GPU job launched, no local tests, no source changes, no push. Prior evidence remains untouched. OPT-05 remains OPEN.

Modal pricing was read at <https://modal.com/pricing>: A100-80GB $0.000747/s, CPU $0.0000131/core/s, memory $0.00000222/GiB/s. Modal explicitly bills application load and idle retention. Existing launcher hard limits are 2 cores/16 GiB, startup_timeout=180 s and scaledown_window=2 s, per job. At $0.00080872/s, input timeouts alone cost $1.4071728; startup/idle reserve adds $0.44156112; combined conservative exposure is $1.84873392, exceeding $1.45 by $0.39873392. Image rebuild charges, if any, are additional. The required prelaunch budget gate fails. No approval file may be executed under this failed condition.

No new numerical parity, routing/state/gradient results, matrix A–F, bottleneck/synchronization confirmation, AdamW throughput, accumulation discrepancy measurement, checkpoint correctness or peak memory was obtained. Calibration cannot be applied to unmeasured results. Existing defaults remain unchanged; no new execution recommendation is supported.

Original F1 reports 144,053 processed tokens/s; OPT-01–04 reports 355,811 supervised tokens/s. These have different token accounting and potentially workload/measurement scope; they are not equivalent speed measurements. OPT-05 has no new measured throughput. Supervised forward/backward timing excludes AdamW and must remain separate from complete optimizer-step timing.

Incremental execution cost this attempt: $0 (zero launches); no new provider GPU invoice exists for this attempt.

## F2 First Learning integration plan — planning only

1. Corpus admission: human review of the pending document sample, explicit rights/provenance decisions and signed family rule, then freeze and verify immutable train/validation/test snapshots. Training reads only load_snapshot. No admission performed.
2. Tokenizer: obtain implementation/dependency and vocabulary decisions, fit only on the frozen train split, hash/version the resulting artifact; evaluate held-out coverage without fitting on validation/test.
3. Document packing: deterministic seeded order, document-boundary reset masks, padding valid masks and matching target masks; preserve split isolation and record packing configuration.
4. Trainer: integrate existing train_step and AdamW with explicit schedule, effective batch and accumulation, seeded data cursor, pinned batches, logging cadence and checkpointed model/optimizer/RNG/data position. Resume must reproduce uninterrupted execution. Record CE separately from per-microbatch auxiliary balance loss, whose product-of-means objective differs from concatenated-batch balance.
5. Evaluation: preregister held-out CE/perplexity, valid-target counts, document/reset handling, evaluation cadence and stopping rules. Check contamination and preserve the untouched test split.
6. Matched-compute baselines: preregister F0/canonical and required Gate D controls on identical admitted splits, tokenizer, effective token budget and evaluation. Report both compute/device time and supervised token counts; separate execution speed from learning quality, and compare equal compute as well as equal tokens where relevant.

F2 implementation/training requires separate authorization and completion of OPT-05 GPU acceptance. No OPT-06 or another optimization milestone begins.
