# NIGHTFALL ZERO: suspended 2026-12-06 (recoverable)

No workload is running. Nothing was deleted. Preserved: source, HF checkpoint `genesis27m-stage-a-b64-20261205` (sha256 fb96f317…aa27, pre-ShareAlike), Modal volumes (`nz-genesis27m`, `nz-snapshots`, `nz-tokenizers`), local frozen snapshots A `4a36f0f7`, B `0cf58f93`, C `d73e2174` (plus `217e858e`), the signed approval (`admission-v2/approval-signed.json`, sha256 287fe9e1…), per-record decisions, quarantine exceptions.

## State
- Admission approved and frozen (A 3,701 docs, B 11,261 convs, C 10,526 pairs); verify problems: none.
- Tokenizer rebound unchanged (model sha 29302e67…) as `tokenizer-genesis27m-lineage2-{A,B,C}` (local + Modal volume).
- Stage A continuation (tag `genesis27m-lineage2-20261206/A`): stopped at step 100 by the train/val gap guard; val bpb 1.794 -> 1.856 -> 1.877. Best = step 0 (parent weights, sha fcb18228…). No improvement.
- Stage B/C: not trained. Interactive chat and five conversations: not delivered.
- Cost: Stage A about $0.12 at config rate; cumulative about $3.9 of $10 (provider billing not re-read).

## Blockers
1. Stage A: restarting the optimizer at lr 3e-4 hurt validation; needs lower lr and fresh-data-weighted mixing (not attempted).
2. `load_snapshot_conversations` rejected absolute paths and compared the wrong revision key; the key fix is uncommitted-then-committed here, the runner works around the path check with a relative path. Unverified on Modal (Stage B launch was interrupted).
3. Model at 27M params on about 14M tokens is unlikely to give coherent conversation; unproven.

Resume: run `infra/modal/genesis27m_lineage2.py::stage` for B-dialogue with parent `genesis27m-lineage2-20261206/A/step-000000.pt`.
