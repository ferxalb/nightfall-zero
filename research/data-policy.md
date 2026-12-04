# Data policy

No generated training text. Require real source URL, immutable revision, document-level reuse review, human approval, byte digest, domain and split. Keep raw and quarantined data outside training. Freeze validation/test before tokenizer fitting. Exact hashes are insufficient: implement near-duplicate and source-family split checks before training. Unknown origin or rights means quarantine. Dataset-level license does not establish document-level rights.

**Amendment (ADR-0006, 2026-12-01):** document-level reuse review may be satisfied by a human-signed source-family admission rule, but only for documents that pass every per-document provenance check and only when the family's stratified human review sample shows zero rights/authorship failures; failures of either kind quarantine.

## Primary corpus on Hugging Face

- Nightfall Zero has one corpus and one permanent dataset, the private repository `ferxalb/nightfall-zero-corpus`. Publish every expansion there as a version of the same corpus. F3-A and F3-B are historical labels. Use release versions and snapshot IDs for current and future work.
- Run exact and near-duplicate checks against the existing admitted corpus and within each incoming batch. Record exclusions and preserve the original provenance, attribution, and historical validation and test assignments.
- Record the owner's review approval with the batch evidence. Keep candidates awaiting technical admission in a review configuration with unassigned splits. Promote a batch to training only after its family and split leakage checks and signed snapshot admission are complete.
- Keep past releases reproducible by pinning the Hugging Face commit and frozen snapshot ID. Record counts and validation results with each new release. The corpus has United States rights scope.
