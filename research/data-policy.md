# Data policy

No generated training text. Require real source URL, immutable revision, document-level reuse review, human approval, byte digest, domain and split. Keep raw and quarantined data outside training. Freeze validation/test before tokenizer fitting. Exact hashes are insufficient: implement near-duplicate and source-family split checks before training. Unknown origin or rights means quarantine. Dataset-level license does not establish document-level rights.

**Amendment (ADR-0006, 2026-12-01):** document-level reuse review may be satisfied by a human-signed source-family admission rule, but only for documents that pass every per-document provenance check and only when the family's stratified human review sample shows zero rights/authorship failures; failures of either kind quarantine.
