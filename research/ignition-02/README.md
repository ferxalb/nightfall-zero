# IGNITION-02

## 1. Admit A1 and freeze

IGNITION-01 is already preserved on Modal and published privately at Hugging Face revision `8062760eac1e2afb99fe66bc3dec7bd64a480053`. The exact parent is `nz-fi/ignition-01-20261204/step-001632.pt` with SHA-256 `b7acae501ffd0ed863487ee1ca38ee9bbe148252c2a3201ec6f7e13f2efeab99`. The selected step file includes AdamW state, scheduler, RNG and training counters. The linked report preserves the validation and public development evidence. [IGNITION-01 report](../ignition-01/REPORT.md)

Review the exact A1 list with `PYTHONPATH=src:. python scripts/fi_corpus_a1.py`. The reproduced proposal is 375 documents, with 332 train, 24 validation and 19 test. Its list digest is `58dc9224d63d3233901e72dca1bd0366ff4df1d853a46f8679df01fee612f3b5`. The predicted snapshot is `217e858ec352ec1e3eea65a747dc435e80a0d707cbe4ee0066ea3f7729cfb121`. Sixteen documents are deferred. The owner supplies the approval statement and human-authorship basis through the existing A1 signing command.

In an authorized US workspace with the pinned promoted release, verified v1 snapshot and frozen tokenizer, run the following after the owner signs.

```sh
PYTHONPATH=src:. python scripts/fi_corpus_reconcile.py freeze
PYTHONPATH=src:. python -m rina.data.cli verify-snapshot \
  data/f3/snapshots/217e858ec352ec1e3eea65a747dc435e80a0d707cbe4ee0066ea3f7729cfb121
PYTHONPATH=src:. python scripts/ignition_02_preflight.py --tokenizer PATH_TO_CANONICAL_F3_TOKENIZER \
  --schedule PRIVATE_OUTPUT_PATH
```

The preflight verifies the exact reviewed list, unchanged v1 train/validation rows, A1 train/validation IDs and curated hashes, frozen tokenizer manifest and round trips. It reports actual tokens, supervised positions, per-domain exposure quotas and the unsigned pair cost projection. Publish the verified corpus through the existing private canonical release workflow. [Dataset release runbook](../f3/DATASET-HF.md)

## 2. Authorize one pair and score the matched endpoints

Use the 5,575,944-parameter FP32 path on the selected parent. Restore weights, AdamW moments and per-parameter counters from the nested `training` state, and verify step 1,632 and the starting v1 validation CE before either arm. Use the same new LR schedule and fixed update count for both arms. Bind the trainer revision, input digests, configuration, measured row quotas, evaluation suite, provider timeout and full dollar cap before launch. The preflight estimates the GPU pair at the measured IGNITION-01 end-to-end rate of 235,048 targets/s. Add separately bounded staging and CPU code evaluation to the campaign authorization and refresh the provider rates. The preflight currently prepares the comparison specification. The training launcher still needs to consume it.

Use full 512-token windows drawn from individual documents with a one-token overlap, so a window contains 511 targets and no target appears twice within an arm. Discard partial windows for this compact comparison and disclose the coverage. In each domain, use the same replay half in both arms. Fill the other half from disjoint v1 windows in the control and unique A1 windows in the candidate. Allocate up to 200 identical 64-window updates using the measured fresh capacity. Put the same domain in each corresponding slot of the two arms. This controls broad domain mix. Report per-source mix, dropped partial windows, and differences in document style or subtopic within each domain. A domain with no A1 windows receives no paired updates and is still scored for retention. Persist full training state, counters, metrics and hashes at baseline, midpoint and equal-exposure endpoint. Treat incomplete or unequal endpoints as incomparable.

Score the common parent and both endpoints with the same public knowledge prompts and executable Python tasks in the existing isolated runner. Record correct/total, paired wins and losses, and confidence intervals. Add frozen A1-validation items about facts and programming concepts represented in unrelated A1 training families. Finalize the prompts, answer rubrics, source-family exclusions and contamination checks before training. Score A1 validation separately from v1 validation. On fixed v1 prompts, record blinded coherence, repetition, and the existing matched 32-versus-512 context score. Use 96 greedy generated tokens for all registered diversity and repetition scores. Keep independent final holdout content sealed until checkpoint and decision lock. [Independent evaluation procedure](../ignition-01/FINAL-EVALUATION.md)

Proposed decision rule for owner review with the campaign. Require a candidate gain over the parent and control on fresh knowledge or executable tasks, with the paired uncertainty reported, at most a two-item decline versus the parent on the public knowledge set, no loss of previously passed code tasks, and no v1 domain worsening by more than 0.02 bpb. Report coherence, repetition and context alongside these gates. Similar endpoints or unclear uncertainty leave data versus capacity unresolved. Continue only the candidate if the functional and retention gates pass and its continuation budget is signed. A material fresh-data gain supports data availability as a limitation. Weak gains with good fit and persistent functional failures support a matched 10.9M capacity probe. Poor fit in both arms warrants reviewing optimization and exposure first. Use 18M when 10.9M results justify the added compute or when a specific capacity hypothesis warrants that direct comparison.

## 3. Acquire toward 50M and 100M in parallel

Measure remaining quotas on each admitted cumulative snapshot with `PYTHONPATH=src:. python scripts/ignition_02_preflight.py --tokenizer PATH_TO_CANONICAL_F3_TOKENIZER --acquisition-gaps SNAPSHOT_PATH`. This uses the scalable frozen-snapshot verifier. Quotas are registered policy targets in millions of train BPE tokens. Each document contributes once after deduplication.

| Cumulative milestone | Narrative and essays | Programming | Natural sciences | Legal |
|---|---:|---:|---:|---:|
| 50M | 22.5 | 17.5 | 9 | 1 |
| 100M | 45 | 35 | 18 | 2 |

The verified v1 baseline is 6,660,568 train tokens. From v1, the 50M milestone requires 43,339,432 additional tokens, led by 19,803,057 narrative and essay tokens and 16,142,050 programming tokens. Recompute the gap after the signed A1 freeze. [Measured v1 counts](../first-intelligence/corpus/reconciliation-report.json)

1. Fill narrative and essays with rights-verified US public-domain original works and essay collections. Pilot pinned Standard Ebooks editions with documented original publication, authorship and third-party content checks. For programming, extend admitted CPython, Django and Rust reference material, then review recovered Rust Book examples and repaired PostgreSQL XML. For science, start with per-article licensed PMC OA explanatory prose and pilot OpenStax titles after edition-level reuse terms and third-party figure exclusions are resolved. Keep new legal intake behind the measured quota. These are intake priorities with unmeasured yields.
2. Register and pin each source family before fetch. Use the existing pinned-file or structured adapters and preserve original bytes, revision, extraction version, author, license, attribution and hashes per document. Use the existing Firecrawl intake for registered HTML with original bytes archived independently. Pilot one tranche per family and calculate eligible BPE tokens after quality, authorship, exact/normalized/near-duplicate, benchmark overlap and family split checks. Expand from measured yield by dividing each remaining token gap by accepted tokens per acquired document. Quarantine ambiguous rights and likely generated material. Preserve source examples as authored.
3. Batch human review by source family. Apply the signed document or family decision gates, freeze a verified immutable snapshot, and publish the approved release privately with hashes, accepted BPE counts by source and domain, exclusions and contamination findings. Preserve the v1 held-out families and recheck the gaps at each release. Run the same loop to 100M after 50M. [Data policy](../data-policy.md)

The Rust Book pilot recovered 676 include/output directives. Its 98 provisionally eligible chapters still await canonical duplicate checks, contamination checks and admission. F5, SEI and hardware profiling use separate workstreams. FP32 remains the comparison path pending independent precision parity evidence.
