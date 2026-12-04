# Data policy

No generated training text. Require real source URL, immutable revision, document-level reuse review, human approval, byte digest, domain and split. Keep raw and quarantined data outside training. Freeze validation/test before tokenizer fitting. Exact hashes are insufficient: implement near-duplicate and source-family split checks before training. Unknown origin or rights means quarantine. Dataset-level license does not establish document-level rights.

**Amendment (ADR-0006, 2026-12-01):** document-level reuse review may be satisfied by a human-signed source-family admission rule, but only for documents that pass every per-document provenance check and only when the family's stratified human review sample shows zero rights/authorship failures; failures of either kind quarantine.

## Primary corpus on Hugging Face

- Nightfall Zero has one corpus and one permanent dataset, the private repository `ferxalb/nightfall-zero-corpus`. Publish every expansion there as a version of the same corpus. F3-A and F3-B are historical labels. Use release versions and snapshot IDs for current and future work.
- Run exact and near-duplicate checks against the existing admitted corpus and within each incoming batch. Record exclusions and preserve the original provenance, attribution, and historical validation and test assignments.
- Record the owner's review approval with the batch evidence. Keep candidates awaiting technical admission in a review configuration with unassigned splits. Promote a batch to training only after its family and split leakage checks and signed snapshot admission are complete.
- Keep past releases reproducible by pinning the Hugging Face commit and frozen snapshot ID. Record counts and validation results with each new release. The corpus has United States rights scope.

## Incremental updates for Genesis

1. Start from the latest verified release in the canonical dataset. Record the Hugging Face commit and snapshot ID used as the reference, the incoming source families and the coverage gap the batch should address. Coordinate acquisition against the existing candidate inventory before fetching.
2. Register each source with its reuse terms, robots review, scope and collection limits. Use the Go module [Firecrawl intake](../tools/firecrawl-intake/README.md) for registered HTML. Archive the original independently and bind it to the Markdown with hashes and human extraction evidence. Use the Go pinned-frame mode for registered programming files and retain original structured source evidence. Preserve originals, provenance, attribution and extraction metadata in the acquisition workspace.
3. Measure unique material within the batch and against the full admitted corpus across all splits. Run quality, authorship, rights, personal-data, near-duplicate, family and leakage checks. Preserve historical held-out assignments. Record exclusions and review evidence, then require signed admission before freezing the next snapshot.
4. Verify the frozen snapshot and measure its train split with the intended tokenizer. Publish the approved expansion as a tagged release in `ferxalb/nightfall-zero-corpus`, with counts by source, domain and split, validation results and artifact hashes. Check repository privacy before upload. Preserve previous releases by commit. See the [release runbook](f3/DATASET-HF.md).
5. For every Genesis variant, load the admitted frozen snapshot and record the release tag, Hub commit, snapshot ID and tokenizer hash in the run evidence. Treat a tokenizer refit as a new training lineage.

## Target training mix for Genesis

Measure unique BPE tokens in the admitted train split using the release tokenizer.
The target by domain is **45% narrative and essays, 35% programming, 18% natural sciences,
and 2% legal**. Prioritize narrative and programming acquisition until their token
gaps close. Within programming, prioritize Rust, Python and SQL, then measure the
contribution of other technical sources. Measure and disclose the realized mix
after applying whole-document admission and historical held-out assignments.
