# NIGHTFALL ZERO — First Learning report

Date: 2026-12-03  
Run: `rina-genesis-smoke-20261203`  
Purpose: bounded legal-text pipeline smoke test; this is not evidence of general intelligence or broad language competence.

## Admission and frozen data

- Signed the existing GovInfo BILLS 118th Congress introduced-bill family rule as Fernando Albornoz, dated 2026-12-03. The unsigned rule remains at `research/f2/execution-20261202/family-rule.UNSIGNED.yaml`; the separate signed copy is `family-rule.SIGNED.yaml` (SHA-256 `13f7986b67e5cf7d8958feb0f7cc7f77e82a1fa370ed667a338ce3bc7afa2bc7`). Scope remains bound to ADR-0006 and decision-log SHA-256 `62df7ba7d0bc7975447529024296b515dc703e955965f541d42a9c7d8ac85f0f`.
- The stated basis is official U.S. Government Publishing Office congressional legislative text from GovInfo, supported by metadata, identifiers, provenance, and integrity checks. This is provenance-based evidence, not an absolute guarantee about AI-assisted authorship.
- Verified all 200 raw records and extracted hashes; no provenance, third-party-rights, or private-bill failures were found. The recorded sample gate passed 50/50. Its existing review entries are blanket owner approvals; they do not contain item-by-item checklist attestations.
- Admitted 199 records. One record was excluded because its heuristic quality flags had not received human review. Frozen snapshot: `711252cc29045574b706f86d8a1df6052f6a1c4007901a328c82c3b3e947f1cf`.
- Frozen split: 181 train documents / 2,218,678 bytes; 8 validation documents / 54,038 bytes; 10 test documents / 83,026 bytes. Test remained untouched and unevaluated.
- Packing checks passed: train 729 rows, 372,047 supervised targets, 178 masked cross-document boundary targets, 294 padding tokens; validation 19 rows, 9,610 supervised targets, 7 masked boundaries, 92 padding tokens. Reset boundaries and split isolation were verified.

## Tokenizer selection

SentencePiece 0.2.1 BPE and Unigram candidates were both trained on train only, each reproducible byte-for-byte across independent fits. Both had full character coverage, zero unknowns, and exact round trips. Under the existing criterion (Unigram must improve validation bytes/token by at least 2% with no worse worst-domain result), BPE was selected: BPE validation 5.6184 bytes/token; Unigram 5.3292 bytes/token (5.15% worse relative to BPE under the recorded comparison). The selected tokenizer model SHA-256 is `e75f560c95e24410ff69b96b18a8b8a0c5f61bdc008b65aa7758ebc6a62b57c4`.

## Training and measured learning

Configuration: Foundation F1, variant E, batch 64, sequence length 512, chunk 64, accumulation 1, FP32, TF32 disabled, one A100-80GB, no pretrained weights. Parameter count: 5,575,944. The smoke subset used 16 train documents, one batch/update per epoch, and stopped at its 10-epoch bound after 10 updates.

| Fixed evaluation | Initial CE | Final CE | Initial bits/byte | Final bits/byte | Relative reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16-document train subset (19,738 targets) | 9.0495 | 8.3055 | 2.2837 | 2.0959 | 8.22% |
| Full validation split (9,610 targets) | 9.0552 | 8.7224 | 2.3236 | 2.2382 | 3.68% |

The per-update training curve is in `training-results.json` and `artifacts/first-learning-20261203/training-metrics.jsonl`. Pre-clip gradient norm: mean 0.6147, min 0.5799, max 0.6830. All eight experts in both loops received gradients on all 10 updates. Mean router loads across updates, by expert 0–7: loop 1 `[12.24%, 12.23%, 12.33%, 16.47%, 8.75%, 12.79%, 12.99%, 12.20%]`; loop 2 `[11.74%, 12.05%, 14.26%, 13.59%, 9.56%, 12.42%, 14.36%, 12.01%]`.

The 16-document subset contains 19,738 supervised target occurrences across 3,747 distinct supervised token IDs, or 15,991 repeated occurrences within the subset. Across 10 updates, the run processed 197,380 supervised target exposures (193,633 exposures beyond the first occurrence per token type). Throughput: 214,802 supervised tokens/s mean per optimizer update, 236,729 on the last update, and 10,616 per provider-billed A100 second for the complete run including initialization, checkpointing, and integrity checks.

Both fixed-set losses and bits/byte improved. The existing proposed smoke threshold required at least 20% training-subset CE reduction; observed reduction was 8.22%, so that threshold was not met. Treat this as a positive learning signal from a short bounded run, not formal threshold acceptance.

## Checkpoint, integrity, and cost

- [First checkpoint](../../../artifacts/first-learning-20261203/checkpoint.pt): 66,983,387 bytes; SHA-256 `9379d0cadf994904f627b559fdb334429f8c0f3e93288d56d1a5a3e33ce4d818`.
- [Best validation checkpoint](../../../artifacts/first-learning-20261203/best-validation.pt): 22,333,429 bytes; SHA-256 `6350d15e244900324b4de66a53531235fed0eeb650ce4df01576512139c0060f`.
- Integrity evidence confirms the main checkpoint is loadable, all weights finite, run identity matches, parameter count is correct, and local bytes match the remote SHA-256. Metrics SHA-256: `e89468854369353dd9dfaff6cc65f7b9983afd3335dd675721aba548bc5010fa`; run manifest SHA-256: `de010a8d910d0fb9d4093b651f04d790b3c9c3c877630266d6c050ce1fcb5626`.
- Two failed launch attempts preceded the completed run: the first repeatedly failed to import `first_learning`; module invocation fixed it. The next stopped on an engine indentation error; that was corrected. The final A100 app completed and saved the checkpoint. Its log also contains a non-fatal PyTorch warning that optional NumPy was unavailable; it did not stop this run.
- Successful run charge: $0.01477031; failed launch charges: $0.00770503; total task metering: $0.02247534. Prior metered consumption was $0.89702484. Cumulative metering is $0.91950018, leaving $4.08049982 before the $0.0225 one-month storage reserve, or $4.05799982 after reserve. Provider billing can lag.

Evidence files: `source-integrity.json`, `tokenizer-selection.json`, `training-plan.json`, `training-results.json`, `billing-final.json`, `volume-staging.json`, and `artifacts/first-learning-20261203/checkpoint-integrity.json`.
