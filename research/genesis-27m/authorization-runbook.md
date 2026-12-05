# RiNA Genesis 27M authorization runbook

No paid call is authorized by this document or by the unsigned draft. The
profile is the first paid gate; each training stage needs a separate signed
plan after its exact data and measured profile are available.

The USD 0.90 profile cap covers Modal only; its 25-minute GitHub Actions job
adds at most USD 0.15 if private-repository included minutes are exhausted, for
a combined USD 1.05 profile ceiling. Each training authorization likewise
binds the Modal stage cap and the 390-minute Actions job cap (USD 2.34 at the
published private-runner rate). The conservative full campaign maximum is
USD 35.52 gross metered ceiling including Actions, before account credits; the
repository's remaining included minutes and compute credits were not checked.
See the README for the per-stage breakdown and billing sources.

## Profile only

1. Review [`authorization.draft.20261205.v4.json`](authorization.draft.20261205.v4.json). It authorizes
   one A100-80GB, 10 warmup updates and 50 measured updates at batch 16 × 512,
   for random test tensors only. No corpus is mounted and no model checkpoint is
   written. The profile commits progress metadata every 10 updates and records
   caught failures. The Modal hard cap is USD 0.90; including the 25-minute Actions job,
   the gross profile ceiling is USD 1.05 before available credits.
2. Copy the draft to a new file named `profile-authorization.json`. Set
   `approver` to `Fernando Albornoz` and `signed_on` to the approval date. Keep
   every plan, source, hardware, time, and cost field unchanged. The CI preflight
   rejects a draft whose bound fields differ. The older
   `authorization.draft.20261204.v3.json` and `authorization.draft.superseded-*.json`
   files have stale digests and must not be signed.
3. Add `research/genesis-27m/LAUNCH` with this JSON, replacing the path if the
   approval file has a different name:

   ```json
   {"authorization": "research/genesis-27m/profile-authorization.json"}
   ```

4. Push the signed authorization and `LAUNCH` to `main`. GitHub Actions checks
   the signature fields, exact source/config hashes, and cap before making one
   Modal call. It commits metadata evidence to
   `research/genesis-27m/results/ci-<run-id>/profile.json`, plus any
   `profile-progress.jsonl` or `profile-failure.json`. If it times out, inspect
   the last committed progress row. Review instantiated parameter count, finite
   initialization/gradients, peak memory, measured
   throughput, recurrent state, and router distribution before preparing any
   training authorization. Profile routing is not evidence of trained expert
   specialization.

## Stage A after profile review

The current eligible snapshot is owner-signed v1+A1, frozen and verified at
`217e858ec352ec1e3eea65a747dc435e80a0d707cbe4ee0066ea3f7729cfb121`. Its exact
schedule is in [`stage-a-a1-budget.json`](stage-a-a1-budget.json): 9,865,007
targets per pass and no more than 39,460,028 target presentations over four
passes. The historical v1-only schedule remains in
[`stage-a-v1-budget.json`](stage-a-v1-budget.json). The A1 approval's
`checklist_attested` field is false; resolve that rights checklist before
broader redistribution or publication. Before a training launch, confirm that
the exact snapshot and tokenizer are present in the private read-only Modal
volumes. The signed Stage A plan must explicitly bind the private Modal training
use and this exact snapshot; the corpus signature alone does not authorize a
paid remote run. No corpus upload occurs before that plan and launch record are
signed. If the artifacts are absent after authorization, upload only those
verified directories (without `--force`):

```sh
uv run --frozen --extra cloud python -m modal volume put nz-snapshots \
  data/f3/snapshots/217e858ec352ec1e3eea65a747dc435e80a0d707cbe4ee0066ea3f7729cfb121 \
  217e858ec352ec1e3eea65a747dc435e80a0d707cbe4ee0066ea3f7729cfb121
uv run --frozen --extra cloud python -m modal volume put nz-tokenizers \
  data/f3/tokenizer-bpe8192-a1 tokenizer-bpe8192-a1
```

Use the profile report stored in the repository to build a data-bound Stage A
plan. Replace `<profile-report>` with its checked-in path and choose a new,
unique campaign tag:

```sh
uv run --frozen --extra cloud --extra tokenizer python -m scripts.genesis27m_training_authorization \
  --stage A \
  --config configs/fi/genesis-27m-stage-a.json \
  --snapshot data/f3/snapshots/217e858ec352ec1e3eea65a747dc435e80a0d707cbe4ee0066ea3f7729cfb121 \
  --tokenizer-dir data/f3/tokenizer-bpe8192-a1 \
  --profile-evidence <profile-report> \
  --tag <new-unique-campaign-tag> \
  --output research/genesis-27m/stage-a-authorization.json
```

Review the generated `data_budget`, `throughput_plan`, source digests, stopping
conditions, private `execution_environment`, parent absence, and cost ceiling.
The signed environment pins the frozen snapshot and tokenizer digests to
read-only volumes, allows train/validation access only, blocks training network
access, and names the private checkpoint destination. The generator refuses a plan if
the actual packed target schedule cannot fit the signed wall-time and cost
limits at 80% of measured profile throughput. Then fill `approver` and
`signed_on` in a copy of that generated file and create
`research/genesis-27m/TRAIN_LAUNCH` with exactly these keys:

```json
{
  "stage": "A",
  "authorization": "research/genesis-27m/stage-a-authorization.json",
  "config": "configs/fi/genesis-27m-stage-a.json",
  "tokenizer_name": "tokenizer-bpe8192-a1",
  "parent_path": ""
}
```

Push only after reviewing that exact plan. The workflow preflight rechecks its
digests and signature fields. Modal repeats the profile, snapshot, tokenizer,
packed-data, and throughput checks inside the private-volume job before model
initialization. It writes append-only checkpoints to the private Genesis
volume; CI returns metadata only.

## Stages B and C

Do not generate B/C authorizations until their respective dialogue/instruction
snapshots, source-level provenance and privacy decisions, conversation sidecars,
validation splits, preserved-tokenizer bindings, and verified parent
checkpoints exist. Stage B uses all dialogue tokens as targets; Stage C masks
loss to assistant text plus `<|end_turn|>`. Each authorization must bind the
exact parent and its own measured data-density/throughput projection.
