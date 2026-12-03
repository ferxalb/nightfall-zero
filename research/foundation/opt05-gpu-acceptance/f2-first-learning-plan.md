# F2 First Learning — integration plan

OPT-05 acceptance is complete. This is planning only; corpus admission, implementation and training have not begun.


1. Corpus admission: human review of the pending document sample, explicit rights/provenance decisions and signed family rule, then freeze and verify immutable train/validation/test snapshots. Training reads only load_snapshot. No admission performed.
2. Tokenizer: obtain implementation/dependency and vocabulary decisions, fit only on the frozen train split, hash/version the resulting artifact; evaluate held-out coverage without fitting on validation/test.
3. Document packing: deterministic seeded order, document-boundary reset masks, padding valid masks and matching target masks; preserve split isolation and record packing configuration.
4. Trainer: integrate existing train_step and AdamW with explicit schedule, effective batch and accumulation, seeded data cursor, pinned batches, logging cadence and checkpointed model/optimizer/RNG/data position. Resume must reproduce uninterrupted execution. Record CE separately from per-microbatch auxiliary balance loss, whose product-of-means objective differs from concatenated-batch balance.
5. Evaluation: preregister held-out CE/perplexity, valid-target counts, document/reset handling, evaluation cadence and stopping rules. Check contamination and preserve the untouched test split.
6. Matched-compute baselines: preregister F0/canonical and required Gate D controls on identical admitted splits, tokenizer, effective token budget and evaluation. Report both compute/device time and supervised token counts; separate execution speed from learning quality, and compare equal compute as well as equal tokens where relevant.

F2 implementation/training requires separate authorization. No OPT-06 or another optimization milestone begins.

Before execution, preregister the first-learning budget, schedule, baseline parameter/compute accounting and acceptance criteria. Use the saved calibration for a matching A100 FP32 T512 workload; record the chosen execution in the trainer manifest. Preserve baseline architecture controls and keep execution selection separate from learning hypotheses.
