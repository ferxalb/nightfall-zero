# RiNA Genesis 27M campaign

Status: architecture, bounded profile plan, conversation packing, Stage B/C trainer,
local multi-turn UI code, corpus audit, and evaluation protocol are prepared. No
Genesis 27M checkpoint, GPU measurement, model generation, sealed human-authored
evaluation suite, or blinded scores exist yet; the UI is not usable as a Genesis
assistant until a checkpoint is trained. No paid remote execution has been
authorized. The first profile
authorization is a separate, sub-dollar gate and permits no corpus access or saved
weights. See the [authorization runbook](authorization-runbook.md) for the exact
signing and launch steps.

## Canonical corpus audit

The latest directly inspected Hub revision is
`ferxalb/nightfall-zero-corpus@a62c2a146310a0f594cca173f90f5c62b51dc8cc`.
Pinned parquet SHA256:
`969e325cb71f560d798f36b27bdb5636cca9295789832f4c31f3939af5b34dc6`.
Pinned BPE-8192 model SHA256:
`29302e67cef72d13d06eb02f5089d1a4627ec34bd748c6c64d7a5ceb2917bfd9`.

The `accepted/train.parquet` contains 4,413 distinct, deduplicated training
documents. Re-tokenized with that exact tokenizer, it contains **21,515,745 token
positions** and **21,511,332 next-token targets**. “Token positions” means
occurrences across unique documents, not distinct vocabulary IDs. The current
owner-signed v1+A1 admission is now frozen locally as
`217e858ec352ec1e3eea65a747dc435e80a0d707cbe4ee0066ea3f7729cfb121` and passes
the repository's full snapshot verifier. It contains **1,537 documents** (1,300
train, 129 validation, 108 test). Directly re-tokenizing its train split with
the preserved BPE-8192 model gives **9,866,307 unique training token positions
/ 9,865,007 next-token targets**. The A1 tranche adds 3,205,739 positions /
3,205,407 targets to frozen v1. The A1 approval has `checklist_attested:false`;
that rights checklist remains required before broader redistribution or
publication. The local training snapshot is content-addressed and verified, but
this campaign still needs a separate signed paid-execution plan.

The 21.516M remote count is a measured accepted-train candidate count, not a
trainable approved count. The release is blocked because:

- The accepted audit lists 5,464 total documents (4,413 train), while
  `release-manifest.json` and `snapshot-manifest.json` still describe the older
  1,162-document snapshot.
- Its training audit adds 3,445 documents / 14,855,177 positions to frozen v1,
  but those 3,445 rows lack `synthetic_status=not_synthetic`, `review_evidence`,
  and `raw_sha256` in the accepted records.
- The canonical Hub repository is currently public, contrary to the project
  requirement that it remain private.
- No new 4,413-document frozen snapshot exists at that Hub revision.

The strict fail-closed count from frozen v1 alone is **6,659,600 supervised
targets**. The now-restored owner-signed v1+A1 snapshot contains **9,865,007
verified train targets**. These positions occur across deduplicated documents,
not vocabulary IDs. Both counts, the snapshot and manifest digests, and the
remaining rights-checklist caveat are recorded in
[`corpus-audit.json`](corpus-audit.json). The expanded 21,511,332 target count
from the latest canonical candidate becomes eligible only after its source
records are reconciled, the repo is private, and a new snapshot is verified. The full metadata-only report is
[`corpus-audit.json`](corpus-audit.json); the pinned parquet and tokenizer remain
under gitignored `data/quarantine/` and are never training inputs.

The verified v1+A1 snapshot is locally available for an initial Stage A as soon
as the bounded profile is measured and a separate Stage A plan is signed. Its
9,865,007 supervised targets per pass and exact four-epoch packed schedule yield
at most **39,460,028 target presentations** before validation early stopping.
This lets the new architecture start while
the larger corpus is repaired; the 100M/250M/500M unique-token milestones count
new deduplicated text, not replayed exposure.

| Milestone | From locally frozen v1 | Including signed A1 (frozen and verified) | If latest 21.516M candidate is repaired and approved |
| --- | ---: | ---: | ---: |
| 100M | 93,339,432 | 90,133,693 | 78,484,255 |
| 250M | 243,339,432 | 240,133,693 | 228,484,255 |
| 500M | 493,339,432 | 490,133,693 | 478,484,255 |

These are text-token occurrences across deduplicated train documents, not
distinct vocabulary IDs. The first two columns are locally frozen; the final
column is an unreconciled candidate.

The current A1 packed-schedule calculation is preserved in
[`stage-a-a1-budget.json`](stage-a-a1-budget.json): 4,828 planned updates, 99.79%
objective-target density after row packing, and 39,542,784 model input positions
before any validation early stop. The earlier v1-only calculation remains in
[`stage-a-v1-budget.json`](stage-a-v1-budget.json) for provenance. These are
pre-profile exposure bounds, not throughput claims or authorizations.

The executable owner-signed v1+A1 train mix is 49.3% narrative, 23.5%
programming, 18.8% natural science, and 8.3% legal by tokenizer positions. Its
per-domain counts are recorded in `corpus-audit.json`. This adds literary
coverage, but no admitted authentic dialogue or instruction pairs; OASST1 and
Dolly remain quarantined candidates and contribute zero approved tokens until
their privacy and source gates pass.

The unreconciled latest accepted-train candidate remains strongly skewed toward programming:

| Domain | Token positions | Share | Existing target |
| --- | ---: | ---: | ---: |
| Programming | 11,753,135 | 54.62% | 35% |
| Natural sciences | 6,244,745 | 29.02% | 18% |
| Narrative and essays | 2,696,943 | 12.54% | 45% |
| Legal | 820,922 | 3.82% | 2% |

If all 21.516M positions are repaired and approved, reaching the first 100M-token
train-split milestone at the existing target mix requires approximately 42.303M
additional narrative tokens, 23.247M programming, 11.755M science, and 1.179M
legal tokens. These are post-dedup train-split token gaps, not byte or document
targets. The 250M and 500M milestones add 150M and 250M further unique approved
train-split tokens, respectively.

## Data acquisition and admission

Pinned OASST1 train/validation Parquet and Dolly JSONL were downloaded to the
gitignored quarantine and audited directly at immutable Hub revisions. No new
public dataset has been copied into the admitted corpus. The metadata-only
[`source-candidate-audit.json`](source-candidate-audit.json) records file hashes,
filters, privacy-pattern counts, and tokenizer coverage; the original text stays
out of Git and the candidate sources remain ineligible until the gates below
pass.

The OASST1 adapter accepts **10,739 train branches** and **535 validation
branches** after English, human-only (`synthetic=false`), review, export, PII
label, conservative email/phone-pattern, branch-integrity, and assistant-ending
filters. Train branches contain 5.149M token positions including repeated
parent messages; deduplicating accepted train messages by exact text hash gives
**21,228 unique message texts and 3,494,537 tokenizer positions**. The pinned
tokenizer has zero unknown IDs and zero exact decode failures on those texts.
Role markers encode to 5 pieces for user, 6 for assistant, and 9 for the
explicit turn end. The raw train split had 62 email and 71 phone-pattern hits;
those messages were excluded. Pattern screening does not replace human privacy
review.

Dolly contains **15,011 records**, or **14,996 exact prompt/context/response
records** after exact deduplication. The candidate adapter excludes all 4,467
records with copied context because the rows lack Wikipedia page identifiers;
it leaves **10,526 unique prompt-response pairs and 1,345,829 tokenizer
positions** after contact-pattern filtering and exact deduplication. That text
has zero unknown IDs and exact decode failures. Seven email-pattern and five
phone-pattern hits were excluded across the source. The dataset card says
Databricks employees authored the instruction and response fields and were
asked not to use generative AI; it applies CC BY-SA 3.0. Human review is still
required. Neither dataset contributes to approved-token totals yet.

A separate Standard Ebooks intake added **16 new public-domain work candidates**
after 155 metadata inspections (139 were rejected before downloading their
text). The extracted files were hash-verified and measured against the preserved
tokenizer: **2,529,181 token positions** / **2,529,165 within-document next-token
targets**, with zero unknown IDs, zero round-trip failures, and no exact duplicate
texts within this batch. Three acquired works contain third-party “courtesy of”
rights markers. All 16 remain unreviewed quarantine candidates and contribute
**zero approved training tokens**; there has been no cross-source deduplication
or human rights/privacy review. The metadata-only evidence is in
[`standard-ebooks-candidate-audit-20261205.json`](standard-ebooks-candidate-audit-20261205.json),
reproducible with [`genesis27m_standard_ebooks_audit.py`](../../scripts/genesis27m_standard_ebooks_audit.py).
The intake made 643 network fetches and reported no acquisition-store integrity
problems. Source texts and candidate logs stay in gitignored `data/f3/`.

| Source | Best role | Decision and gate |
| --- | --- | --- |
| OpenAssistant OASST1 | B dialogue; selected pairs for C | Human crowd-sourced conversation trees. Keep English, human/non-synthetic, reviewed, exported, non-deleted branches; require PII and content-label checks; do not retain user IDs. Resolve the OASST1 Apache-2.0 card against Common Pile's Apache-2.0/CC-BY-4.0 provenance before admission. |
| Gutenberg Dialogue | A narrative/dialogue-rich text | 14.77M English utterances in the published extraction; speaker and scene boundaries are heuristic. MIT covers repository code, while each underlying book still needs item-level US public-domain/reuse and author/work provenance. Use original source books and preserve book-level split families. |
| Databricks Dolly 15K | C instruction tuning | Human-authored instruction/context/response records under CC-BY-SA-3.0. Require attribution, privacy screen, and an explicit share-alike redistribution decision before admitting records. |
| Common Pile | A, source by source | Do not import the 8TB collection wholesale. Its sources have differing licenses and provenance. Admit only named sub-sources whose underlying author, license, privacy, duplication, and synthetic-content status pass this project's gates. |
| Public-domain literature | A | Prioritize distinct authors and works, not duplicate editions. Confirm U.S. term basis, publication record, original bytes, extraction integrity, and work-family splits. |
| Openly licensed education and factual explanations | A | Prefer CC0, public domain, or clearly permitted commercial training uses. Review authorship and whether question-answer pairs were model-generated. Exclude NC terms unless separately licensed. |
| Human-written programming documentation/examples | A | Pin repository commits, inspect file-level license and authorship history, screen post-2022 generated contributions and third-party snippets, preserve attribution, and split by repository/project family. |

TinyStories is excluded because its stories were generated with GPT-3.5/4.
CLASS-IT is not imported as a whole: its Switchboard dialogue component is a
human-data candidate subject to its own source/privacy/license checks, while its
Simple-Wikipedia question-answer augmentation was generated by Llama-3.2 and is
ineligible here. No distillation, generated rewrites, generated answers, or
external model weights enter Genesis.

## Training stages

1. **A — foundational language acquisition.** From random initialization using
   the exact Foundation configuration in `configs/models/genesis-27m.yaml` and
   an approved frozen corpus. The first eligible input is the verified v1+A1
   snapshot while the unreconciled extension and additional human-written
   material are repaired and reviewed in parallel. The existing FI trainer
   supplies Stage A's validation, early stopping, held-out isolation,
   hash-bound checkpointing, and usable-v0 language benchmarks. The initial
   run should use the latest eligible snapshot as soon as it passes freeze;
   corpus growth toward 100M unique approved token positions proceeds in
   parallel. The Stage A configuration has a 100M exposure ceiling and four-pass
   limit; the current exact A1 packed snapshot limits the first run to 39.460028M
   target presentations. Each authorization binds the smaller of the configured
   ceiling and the exact eligible packed stream.
2. **B — communicative acquisition.** Continue from A with verified human
   dialogue. Preserve conversation and speaker turns and use only actual
   conversations; the new loss trains on the whole dialogue text so both sides
   establish context. Proposed hard ceiling: 10M supervised target positions.
3. **C — instruction acquisition.** Continue from B on human-written
   prompt-response pairs. User/context tokens condition the response but receive
   zero loss; assistant text and explicit `<|end_turn|>` receive loss. Proposed
   hard ceiling: 2M assistant target positions. Stage C disables the all-token
   router balance term so no auxiliary loss is computed on context tokens.

Stage A retains validation-bpb patience and divergence stops. Stages B/C validate
at each registered interval and stop on four non-improving evaluations (0.002
CE margin), 0.3 CE divergence, nonfinite values, or any hard step/token/epoch/
time/cost limit.

These exposure ceilings are execution limits, not claims that these corpora have
already been admitted. Actual stage configs must bind the frozen snapshot,
conversation sidecar, tokenizer, parent checkpoint, source manifests, runtime,
and measured-throughput cost plan. Each stage writes an initial checkpoint and
append-only checkpoints on evaluation, with private-volume commits after each.
Validation is read-only; training never reads the test split. Stage A's
integrity manifest inventories every `.pt` file. Stages B/C write a consolidated
integrity manifest for every checkpoint and per-checkpoint manifest; the Actions
job preserves those sidecar manifests with the run metadata, without copying
weights or corpus text into Git.

## Architecture accounting

`genesis27m_accounting.py` computes **26,727,060** parameters exactly from the
Foundation module structure. Per-token expert usage is top-1 for each of two
shared recurrent loops: **11,858,580 active parameter uses/token**. Unique
active parameters range from 9,380,500 (same expert twice) to 11,858,580
(different experts); under uniform independent routing the expected unique
active count is 11,548,820. These are structural counts, not measured routing.

The current FP32 estimate is 106,908,240 bytes of weights, 407.82 MiB for
weights+gradients+two Adam moments, and 320 KiB of recurrent state per sequence
(two loop states, 10 heads, 64×64 each). At sequence length 512, logits alone
are 16 MiB per sequence. Approximate training cost is 13,798,400 forward MACs
per token (82,790,400 FLOPs/token using the 6×-MAC convention). Peak activation
memory, initialization loss, expert load, and target throughput are **not
measured yet**. Recurrent-state size is not a guaranteed recall capacity.

## First remote action and authorization

[`authorization.draft.20261205.v4.json`](authorization.draft.20261205.v4.json) is the unsigned, cost-bound profile
draft. The preserved `authorization.draft.superseded-*.json` files and the
older `authorization.draft.20261204.v3.json` have stale plan digests and must
not be signed or launched. The current draft
binds one 10-warmup +
50-measured-step profile to the exact width-640 configuration and source hashes.
It requests one A100-80GB in the broad U.S. region, FP32, batch 16 × sequence
512, no retries, no corpus mount, no checkpoint, and a 720-second function
timeout plus 180-second startup timeout. It measures instantiated parameter
count, initial/gradient stability, peak GPU memory, throughput, recurrent state,
and initial/post-profile expert routes. Random IDs are test tensors; all
temporary profile weights are discarded. The job commits compact progress
metadata every ten updates and records caught failures, so a timeout preserves
the latest measurements without saving weights.

At Modal's published A100-80GB, CPU, and memory rates with the broad-U.S. 1.15
multiplier, the maximum profile estimate is **USD 0.8870**, below the signed cap
of **USD 0.90**; the expected estimate is USD 0.6080. The source-bound GitHub
Actions profile job has a 25-minute cap, adding at most USD 0.15 if private
repository included minutes are exhausted. The profile's combined maximum is
therefore **USD 1.05**. Rates were checked on 2026-12-04 against [Modal
pricing](https://modal.com/pricing), the [region multiplier table](https://modal.com/docs/guide/region-selection), and [GitHub Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions).
That approval covers only the profile.
It does not authorize corpus acquisition, model training, checkpoint
publication, or an inference service.

The Stage A/B/C authorization builder will only produce a draft after that
exact profile result and an eligible stage snapshot are present. It simulates
the exact packed stream (including Stage C's assistant-only mask), binds the
maximum target exposure, input-position density, measured profile digest and
throughput, projected duration, stopping conditions, tokenizer and snapshot
digests, parent checkpoint, and per-stage cost cap. The training job recomputes
the packed-data budget from the private volume before initializing the model.

After the profile and data release pass, a separate proposed training envelope
is Stage A 6 hours, B 1 hour, and C 1 hour, with configured caps of 100M / 10M /
2M target positions. Using the same current rates, a 180-second startup allowance,
and USD 0.05 per job for image/storage overhead yields a modeled Modal worst case
of **USD 28.33** including the profile. The rounded Modal caps sum to **USD
28.35** (profile USD 0.90, A USD 20.31, B USD 3.57, C USD 3.57). GitHub
Actions binds a 390-minute runner ceiling per training job at USD 0.006 per
minute, adding at most USD 2.34 per job if included minutes are exhausted. The
full profile + A/B/C campaign therefore has a conservative combined ceiling of
**USD 35.52** (USD 28.35 Modal + USD 7.17 Actions), before any account credits.
Each stage's unsigned authorization binds both its Modal cap and runner cap.
Public-repository standard runners are free; private-repository charges depend
on included-minute balance. Account credits and remaining included minutes were
not inspected. The implied minimum rates for the full configured token caps are
4.63k t/s for A, 2.78k t/s for B, and 0.56k t/s for C; the exact Stage A
schedule uses at most 39.460028M targets before early stopping, and its draft
will be re-costed from the measured profile. Re-cost from the measured profile
and exact frozen datasets;
do not sign or launch training if these budgets cannot deliver the registered
token ceilings. Pricing must be rechecked at signature time.

The authorization workflow is GitHub Actions → local exact-plan preflight →
Modal. No `LAUNCH` file is present, so nothing runs on push. Checkpoints and
corpora stay in private volumes; only metadata evidence is written back to Git.

## Research principles adopted

- TinyStories demonstrates that small models can learn on small text budgets,
  but its GPT-generated story corpus is excluded.
- Scaling Data-Constrained Language Models shows that repeats can be useful in
  constrained regimes, with returns diminishing; use a four-pass ceiling while
  unique data grows rather than repeatedly optimizing the 5.58M checkpoint.
- OASST supplies human conversations and labels; keep whole trees and use its
  annotation fields for privacy and quality filtering.
- Common Pile's breadth is useful for finding source families, but not a blanket
  license grant. Make admission decisions at the source level.
- BabyLM 2024/2025 motivates small-data experiments with grammar, task, and
  generalization evaluations. CLASS-IT's sequential conversation/instruction
  comparison motivates separate B then C stages, but its generated QA portion
  is excluded.
- InstructGPT supports the use of human demonstrations for instruction
  following. This campaign uses supervised demonstrations only; preference
  modeling, RLHF, synthetic feedback, and pretrained weights are outside scope.

## Current blockers

1. Latest Hub release needs manifest reconciliation, per-record evidence repair,
   privacy correction, a new verified frozen snapshot, and a re-bound tokenizer
   manifest.
2. OASST1/Dolly/Gutenberg/Common Pile source records have not yet passed
   source-specific license and privacy review into frozen conversation splits.
3. Owner signature is blank in the profile and Stage A drafts. No paid
   execution has begun.
4. The A100 profile must measure actual target throughput and memory before the
   training authorization can be finalized.
5. The sealed human-authored evaluation file and rater assignments must be
   created outside Git and its digest registered before model comparison.

## Primary references

- [TinyStories, arXiv:2305.07759](https://arxiv.org/abs/2305.07759)
- [Scaling Data-Constrained Language Models, arXiv:2305.16264](https://arxiv.org/abs/2305.16264)
- [OpenAssistant Conversations, arXiv:2304.07327](https://arxiv.org/abs/2304.07327)
- [The Common Pile, arXiv:2506.05209](https://arxiv.org/abs/2506.05209)
- [BabyLM 2024 proceedings](https://aclanthology.org/volumes/2024.conll-babylm/)
- [BabyLM 2025 proceedings](https://aclanthology.org/volumes/2025.babylm-main/)
- [CLASS-IT, ACL Anthology](https://aclanthology.org/2025.babylm-main.30/)
- [Training Language Models to Follow Instructions with Human Feedback, arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
- [Gutenberg Dialogue, ACL Anthology](https://aclanthology.org/2021.eacl-main.11/)
- [OASST1 dataset card](https://huggingface.co/datasets/OpenAssistant/oasst1)
- [Dolly 15K dataset card](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
- [Common Pile dataset](https://huggingface.co/common-pile)
