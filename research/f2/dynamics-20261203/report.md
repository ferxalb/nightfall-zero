# F2 learning dynamics — measured results (registered protocol, launch 2)

All numbers are read from `results/*/{summary.json,metrics.jsonl,generations.jsonl,integrity.json}`, `results/fetch.log`
(Modal volume listing, first-checkpoint re-hash, Modal billing report). Single seed (20261202), one corpus, one source
family. A100-80GB, FP32, TF32 off, deterministic algorithms, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

## Integrity and replication
- First checkpoint re-hashed after the experiment: `9379d0ca…d818` — unchanged. Modal app `nightfall-zero-dynamics` stopped, 0 tasks.
- Replication: `subset16-f1` updates 1–10 train CE and the step-0 / step-10 train-subset and validation evaluations are
  **bitwise identical** to the original run (all 10 + 4 comparisons exact), even with the CUBLAS variable added.
- All 4×(4 model-only + 1 full) checkpoints reload, are finite; final model matches live state (all arms). ~156 MB per arm.
- F1 arms share init SHA-256 prefix `3eb00f4f…` (same initialization); 5,575,944 parameters.

## Learning curves (CE nats / bits-per-byte / perplexity)
| arm | step | train-subset16 CE | validation CE | val bpb | val ppl |
|---|---|---|---|---|---|
| full-f1 | 0 | 9.0495 | 9.0552 | 2.3236 | 8,563 |
| | 10 | 8.7145 | 8.7143 | 2.2361 | 6,090 |
| | 20 | 7.8162 | 7.7925 | 1.9996 | 2,422 |
| | 50 | 6.1536 | 6.2771 | 1.6107 | 532 |
| | 100 | 5.4672 | 5.8062 | 1.4899 | 332 |
| subset16-f1 | 10 / 20 / 50 / 100 | 8.3055 / 6.7489 / 2.9128 / 1.2386 | 8.7224 / 7.9271 / 7.1258 / 7.2303 | 2.2382 / 2.0341 / 1.8285 / 1.8553 | 6,139 / 2,771 / 1,244 / 1,381 |

`full-f1` full-train-split CE: 9.0558 → 8.6691 → 7.7241 → 6.0708 → 5.4412 (−39.9%). Validation CE reduction at 100: 35.88%
(subset16 train-subset reduction 39.59%). `subset16-f1`: train 86.3% down, validation best at update 50 (7.1258) then
**rising** to 7.2303 at 100 — memorization of 16 documents (100 passes, 99% repeated exposure).

## Exposure
- `full-f1`: 3,107,102 supervised target exposures; 372,047 unique positions per epoch; 8.35 passes; 2,735,055 repeated (88%); 7,781 distinct token ids.
- `subset16-f1`: 1,973,800 exposures of 19,738 unique positions; 100 passes; 1,954,062 repeated.

## Optimization, routing, update magnitudes (F1)
- LR: warmup to 1.0e-3 at update 20, cosine to 1.0e-4 at 100. Pre-clip grad norm: full 0.345–1.249 (clipped on 10/100 updates), subset 0.358–1.038 (5/100). No expert had a missing gradient on any update (both arms).
- Relative per-update parameter change peaks at update ~20: full shared 1.5%, stable 1.46%, plastic 2.49%; at update 100 ≈ 0.1% for all. Displacement from init (relative to init norm) at 100, full: shared 0.528, stable 0.334, plastic 0.435. Plastic parameters move more per update than stable ones at peak LR.
- Routing (normalized load entropy; 1 = uniform): start 0.993–0.996. `full-f1` at update 20: validation 0.884 / **0.596**, max expert load 0.645 (loop 2), min load 0.006 — at update 50 min load 0.017–0.022, at 100 validation 0.941/0.957 (recovered). Collapse flags fired at update 20 (both loops, validation and train), at 50 and 100 on the train-full set (min load just under 2%), and on 82 of 200 loop-steps during training. `subset16-f1` had no collapse flag at any evaluation (min entropy 0.912).

## Extended smoke acceptance ESA-100 (registered thresholds, unchanged) — `full-f1`
(a) finite, all experts received gradient every update: **met**. (b) no collapse indicator at any evaluation point: **NOT met** (update 20, also 50/100 on train-full). (c) fixed-subset CE reduction ≥20%: met (39.59%). (d) validation reduction ≥10% and non-increasing 10→20→50→100: met (35.88%; 8.7143, 7.7925, 6.2771, 5.8062).
**ESA-100: FAIL** on criterion (b). The original 20%/10-update smoke acceptance remains failed and is untouched.

## Controls (matched data order, updates, schedule, optimizer; parameter counts 5,576,028 recurrent, 5,575,959 dense)
| | recurrent (GRU) | dense (attention) | F1 |
|---|---|---|---|
| validation CE step 0 → 100 | 60.51 → 15.11 | 199.94 → 17.87 | 9.06 → 5.81 |
| pre-clip grad norm range | 2.3–107 (clipped 100/100) | 1.3–52.7 (clipped 100/100) | 0.35–1.25 |
| mean train-step tokens/s | 18,148 | 42,054 | 290,841 |
| arm loop wall s (incl. eval+generation) | 252.4 | 137.3 | 45.7 |
**Not a valid architecture comparison:** both controls start at CE 60 and 200 (ln 8192 = 9.01) because `Control` ties an N(0,1)-initialized embedding to the output without scaling; their "reduction" percentages measure recovery from a badly scaled initialization. Compute figures reflect these reference implementations (per-fragment Python loops), not architectural efficiency.

## Generations (greedy, 6 fixed prompts, diagnostic only)
Update 0: degenerate repeats (` Network Network…`). Updates 50–100 (F1): whitespace/indent runs, `(A) the`, `as the as the`, ``` `` ``` and
`In general.--The` fragments; no coherent text. Controls: similar formatting runs. These show learned surface statistics of
bill formatting at most; they do not separate memorization from generalization and are not evidence of reasoning.

## Cost (Modal billing report, `results/fetch.log`)
- `nightfall-zero-dynamics` app: **USD 0.38107757** metered (≈482 billed A100-seconds at the plan rate; app alive 16:14:45–16:23:37 UTC). Failed workflow attempts 1–2 made no Modal call (USD 0); launch 2's preflight and the fetch workflow used no GPU.
- Storage ≈ 0.58 GiB added; at the previously used reserve rate (USD 0.0225 per 0.25 GiB-month) ≈ USD 0.052/month. Exposure ≈ USD 0.43 of the USD 1.50 limit; remaining F2 budget ≈ USD 3.62 (4.05799982 − 0.38107757 − ~0.052). Provider billing can lag; the job-level wall time was lost (see below).

## Defect recorded
The launcher failed to deserialize the remote return value (`TorchVersion`), so job-level fields were not returned; arm evidence was recovered from the volume (`amendments.md`). Experiment code and results are unaffected.

## Interpretation
1. **Evidence of learning: yes, within narrow limits.** Deterministic, exactly replicated start; held-out validation CE fell monotonically 9.055 → 5.806 (bpb 2.324 → 1.490) with a small train–validation gap in `full-f1`. Single seed; early gains from a near-uniform start are consistent with learning token/format frequencies (hypothesis, not tested).
2. **Extended smoke acceptance: not met** (ESA-100 fails on routing-collapse indicator at update 20; transient, recovered by 100, but the registered rule is not relaxed).
3. **Generalization: only to 8 held-out documents of one source family**; `subset16-f1` demonstrates overfitting after ~50 updates.
4. **Architectural superiority: not established** — controls are confounded by initialization scale, one seed, no tuning.
Possible follow-ups (not run, need authorization): control init scaled comparably (e.g. 1/√width embedding), seed replicates, a routing-stability look at the LR peak (update ~20).
