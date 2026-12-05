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

1. Review [`authorization.draft.20261204.v3.json`](authorization.draft.20261204.v3.json). It authorizes
   one A100-80GB, 10 warmup updates and 50 measured updates at batch 16 × 512,
   for random test tensors only. No corpus is mounted and no checkpoint is
   written. The Modal hard cap is USD 0.90; including the 25-minute Actions job,
   the gross profile ceiling is USD 1.05 before available credits.
2. Copy the draft to a new file named `profile-authorization.json`. Set
   `approver` to `Fernando Albornoz` and `signed_on` to the approval date. Keep
   every plan, source, hardware, time, and cost field unchanged. The CI preflight
   rejects a draft whose bound fields differ.
3. Add `research/genesis-27m/LAUNCH` with this JSON, replacing the path if the
   approval file has a different name:

   ```json
   {"authorization": "research/genesis-27m/profile-authorization.json"}
   ```

4. Push the signed authorization and `LAUNCH` to `main`. GitHub Actions checks
   the signature fields, exact source/config hashes, and cap before making one
   Modal call. It commits metadata evidence to
   `research/genesis-27m/results/ci-<run-id>/profile.json`. Review instantiated
   parameter count, finite initialization/gradients, peak memory, measured
   throughput, recurrent state, and router distribution before preparing any
   training authorization. Profile routing is not evidence of trained expert
   specialization.

## Stage A after profile review

The initial eligible snapshot is the frozen v1 snapshot in
[`stage-a-v1-budget.json`](stage-a-v1-budget.json). The report binds 6,659,600
targets per pass and no more than 26,638,400 target presentations over four
passes. Before launching, confirm that the exact snapshot and tokenizer are
present in the private read-only Modal volumes. If they are absent, upload only
those verified directories (without `--force`):

```sh
uv run --frozen --extra cloud python -m modal volume put nz-snapshots \
  data/f3/snapshots/1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb \
  1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb
uv run --frozen --extra cloud python -m modal volume put nz-tokenizers \
  data/f3/tokenizer-bpe8192 tokenizer-bpe8192
```

Use the profile report stored in the repository to build a data-bound Stage A
plan. Replace `<profile-report>` with its checked-in path and choose a new,
unique campaign tag:

```sh
uv run --frozen --extra cloud --extra tokenizer python -m scripts.genesis27m_training_authorization \
  --stage A \
  --config configs/fi/genesis-27m-stage-a.json \
  --snapshot data/f3/snapshots/1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb \
  --tokenizer-dir data/f3/tokenizer-bpe8192 \
  --profile-evidence <profile-report> \
  --tag <new-unique-campaign-tag> \
  --output research/genesis-27m/stage-a-authorization.json
```

Review the generated `data_budget`, `throughput_plan`, source digests, stopping
conditions, parent absence, and cost ceiling. The generator refuses a plan if
the actual packed target schedule cannot fit the signed wall-time and cost
limits at 80% of measured profile throughput. Then fill `approver` and
`signed_on` in a copy of that generated file and create
`research/genesis-27m/TRAIN_LAUNCH` with exactly these keys:

```json
{
  "stage": "A",
  "authorization": "research/genesis-27m/stage-a-authorization.json",
  "config": "configs/fi/genesis-27m-stage-a.json",
  "tokenizer_name": "tokenizer-bpe8192",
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
