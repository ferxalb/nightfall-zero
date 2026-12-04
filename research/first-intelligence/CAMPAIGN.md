# First Intelligence campaign (prepared 2026-12-04; NOT launched, NOT signed)

Goal: the most capable RiNA Genesis checkpoints that the approved data and a small budget allow, and that can be used, evaluated and
inspected directly with `rina.inference`. Architecture: the validated Foundation (F1 semantics, FP32, chunk_wy + grouped backends).
No new architecture is tested here (F5 stays parallel research).

## What the evidence says (measured unless marked)

| fact | value | source |
|---|---|---|
| F1 A100 FP32 training throughput | 331k supervised tok/s (median, core step) | `research/f3a/results/f1-s*/summary.json` |
| cost per 1B training tokens, F1 | USD 2.59 (list price × 1.15 region) | `campaign.json` |
| v1 unique train tokens | 6,659,600 | F3-A manifest |
| F3-A exposure | 32.7M tokens = 4.9 passes, 1000 updates | same |
| validation bpb, step 800 → 1000 (3 seeds) | 1.956→1.931, 1.937→1.912, 1.933→1.909 | same |
| best existing checkpoint (validation) | 1.8862 bpb (F4-01 s20261212 a4, 300 extra replay updates) | `selection.json` |

The curve is still falling at the end of every F3-A run, and the selected checkpoint is a base model with 300 more updates. **F1 stopped
because of its step budget, not because the data was exhausted.** Compute is cheap (cents per run). The binding resource is unique
approved text: 6.66M tokens in v1.

**Scaling with data at fixed N = 5.58M.** Fit `bpb(D) = E + A·D^−α` on each seed's validation points past warmup (8 points per seed,
RMSE ≤ 0.0104 bpb): α = 0.22 / 0.30 / 0.34. The asymptote E is poorly identified (0.90–1.30), so read the curves only within or
near the measured range. Extrapolated to 8 passes: 1.810 / 1.798 / 1.803 bpb. These are upper bounds on the benefit, not
predictions: repeated data loses value past about 4 passes (Muennighoff et al. 2023, *Scaling Data-Constrained Language Models*)
and the cosine schedule shapes the late curve.

**Scaling with size (parameters N).** This is not measured in this project: every trained checkpoint has N = 5.58M. The campaign
measures it first (phase L) instead of assuming it.

| arm | width / heads / hidden | params | train FLOP/token | USD / 1B tokens* | expected arm USD* |
|---|---|---:|---:|---:|---:|
| F1-d256 | 256 / 4 / 512 | 5.58M | 21.4M | 2.59 | 0.63 |
| W-d384 | 384 / 6 / 768 | 10.9M | 38.0M | 4.61 | 0.86 |
| W-d512 | 512 / 8 / 1024 | 18.0M | 58.5M | 7.10 | 1.15 |
| ~~W-d768~~ (removed) | 768 / 12 / 1536 | 37.2M | 111.5M | 13.51 | — |

W-d768 was removed: with at most 15M unique approved tokens (v1 + v2) it would see under 0.5 unique tokens per parameter (`DECISION.md` §4).

\* ASSUMPTION: larger widths reach the same achieved FLOP/s as F1 FP32 (7.1 TFLOP/s, 36% of the 19.5 TFLOP/s FP32 non-tensor peak).
Wider GEMMs normally do better, so this is conservative. The A0-deep job (`a0/`) measures the real values. The expected cost
assumes the full 16 passes with no early stop.

## Design

**Phase L (ladder).** Three arms, one seed (20261219), on the bound frozen snapshot. Each arm runs up to 16 passes of its train
split (3,271 updates of 64×512 on v1), with peak lr 1e-3 / 8e-4 / 6e-4 (smaller for wider models, an ASSUMPTION; F1's
1e-3 is the validated value), warmup 2%, and cosine to 0.1. Validation runs every 100 updates; a weights checkpoint is kept at
every evaluation (append-only).

**Rule L→M (pre-declared, `fi_plan.choose_main`, digest bound in the authorization).**
- **Go condition:** the lowest ladder bpb is below 1.8862 − 0.0216. Otherwise the campaign stops after phase L, having bought
  only the size-scaling curve.
- **Choice:** the smallest width within 0.0216 bpb (the F3-A seed spread) of the lowest.

**Phase M (main).** The chosen width with three fresh seeds (20261220–22), same settings. These give three directly usable
checkpoints, each with its whole curve.

**Stopping conditions (per arm, first wins, all recorded):**
- 16 passes, or the step/token cap;
- `max_seconds` = 1.5 × estimate + 300 s, or its estimated-USD equivalent;
- early stop: no validation improvement > 0.002 bpb in 4 evaluations (≈ 2 passes);
- divergence: validation more than 0.3 bpb above its best;
- a non-finite loss or validation value;
- provider timeout (`max_seconds` + 600 s);
- no retries.

**Campaign cost.** The expected ladder cost is USD 2.63. The worst case, with every timeout hit and the most expensive main row,
is USD 11.48 (`budget.json`). The proposed limit of USD 12.00 (previously 18.50 with d768) is bound exactly by the draft.
Re-cost from the A0-deep measurements before signing (`DECISION.md`).

**Data.** Training reads only `fast.verified_rows`, which runs `load_snapshot` and checks the content address and provenance.
The draft binds v1 (`1c148df3…`), because v1 is the only frozen snapshot today. Once v2 is frozen and staged to the `nz-snapshots`
volume:
1. set `SNAPSHOT`, its two manifest digests and `UNIQUE_TRAIN_TOKENS` in `infra/modal/fi_plan.py`;
2. re-run `make_authorization.py`.

Every budget then scales with the token count.

## Separate data requirements: Genesis Alpha vs F5

- **Genesis Alpha (this campaign)** trains on ALL admitted documents of the newest frozen release (v1, plus v2 once frozen). It
  keeps v1's historical validation and test splits; the test split is never read during training or selection.
- **F5** (`research/f5/CORPUS-REQUEST.md`) trains only on the non-v1 documents of a release after v1, and uses v1 validation
  read-only as its old-family evaluation.

The two lineages share the tokenizer, but no checkpoint crosses between them.

## Owner action (one signature)

1. Copy `authorization.draft.json`, then fill `approver` and `signed_on`.
2. Write `research/first-intelligence/LAUNCH` = `{"campaign": "<path of the signed copy>"}`.
3. Push to this branch or to `main`.

`.github/workflows/fi.yml` verifies every arm locally, runs phase L, applies the rule, runs phase M or stops, and commits the
JSON evidence. Afterwards:
- publish the checkpoints to `ferxalb/nightfall-zero-checkpoints` under a NEW tag (separate CPU job, same pattern as
  `f4_02_publish`);
- run `scripts/rina_select.py` with the new checkpoints added.

Changing any bound source invalidates the signature (by design): re-run `make_authorization.py`.
