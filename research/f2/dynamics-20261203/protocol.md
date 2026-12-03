# F2 Genesis learning dynamics — pre-registered protocol (written and committed BEFORE any execution)

Date: 2026-12-03. Owner authorization: chat message of 2026-12-03 (`authorization.json`): up to 100 cumulative
optimizer updates, additional spend limit USD 1.50 out of the remaining F2 budget USD 4.05799982, startup/idle/
storage/execution all counted, A100-80GB only. No OPT-06, no architecture change, no synthetic data, no pretrained
weights, no tools, no BF16/TF32, no tolerance relaxation, no corpus expansion, test split untouched.

## 1. Preserved first result (never modified)

- Checkpoint SHA-256 `9379d0cadf994904f627b559fdb334429f8c0f3e93288d56d1a5a3e33ce4d818` (66,983,387 bytes),
  volume `nz-checkpoints`, run `rina-genesis-smoke-20261203`. New runs write only under `rina-dynamics-20261203/`;
  the job verifies the hash before the first arm and after the last and records both.
- The original smoke acceptance (proposed 20% fixed-subset CE reduction in 10 updates; observed 8.22%; NOT met) is
  frozen in `original-smoke-acceptance.json`. It is not re-scored, relaxed or reinterpreted below.

## 2. Preflight findings (read from committed evidence; no new execution)

- Initial CE 9.0495 (fixed 16-doc train subset) and 9.0552 (validation); ln(8192)=9.011, i.e. near-uniform start.
  Final after 10 updates: 8.3055 / 8.7224. Bits/byte 2.2837→2.0959 and 2.3236→2.2382.
- Exposure: 16 of 181 train docs; 19,738 supervised targets per epoch; one 39-row update per epoch; 10 updates = 10
  passes = 197,380 exposures of 19,738 unique target positions (every position seen 10×; 177,642 repeated).
  3,747 distinct supervised token ids.
- Isolation: validation (8 docs) and train id sets are checked disjoint in the runner; the test split is never read.
- Schedule: `warmup_steps=20, max_steps=200`. The learning rate at update 10 was 5.0e-4, still inside warmup. The
  schedule did NOT terminate at 10; the run was cut by `max_epochs=10`. Gradient norm (pre-clip) 0.58–0.68.
- Final execution-source digest: the original `run_id` `a0cdfc00…6d6b` was recomputed exactly from the HEAD sources
  (engine/step/controls/generation, packing/tokenizer), config, bound manifest hashes and `torch 2.15.0+cu132`,
  CUDA 13.2 — the sources at HEAD are the sources that ran.
- Checkpoint continuation is NOT used: `engine.run(resume=…)` refuses any config change (the run identity hashes the
  config), and the 16-document regime would reach 100 passes of the same 19.7k targets. Instead: a separate,
  reproducible 100-update experiment from the same initialization (same seed 20261202).
- The NumPy warning is non-fatal; no dependency is added.

## 3. Arms (identical: Foundation F1, variant E, 5,575,944 parameters, B64, T512, chunk 64, accumulation 1, FP32,
TF32 off, deterministic algorithms, AdamW lr 1e-3, wd 0.1, betas (0.9,0.95), clip 1.0, balance 0.01, seed 20261202)

Schedule for all arms: warmup 20 updates (identical to the original for updates 1–10), cosine to 0.1×lr at update
100 (`max_steps=100`; the original `max_steps=200` is not extended or altered).

| arm | model | train data | purpose |
|---|---|---|---|
| `subset16-f1` | F1 | same 16 docs as the original | reproduce updates 1–10 exactly; characterize 100-pass repetition |
| `full-f1` (primary) | F1 | all 181 train docs (729 rows, 372,047 targets/epoch) | learning dynamics with far less repetition |
| `full-recurrent` | GRU control h=926, w=252 | as `full-f1` | matched exposure control |
| `full-dense` | causal attention + dense FFN, w=292, h=4599 | as `full-f1` | matched exposure control |

Controls use `rina.training.controls.Control` unchanged, identical data order, schedule, optimizer, seed and
updates; parameter counts must be within 1% of 5,575,944 (fail-closed; analytic counts 5,576,028 and 5,575,959).
Compute differences (measured wall time, tokens/s, parameters) are reported separately; no FLOP claims.

Replication check (pre-registered): `subset16-f1` step-0 evaluation and updates 1–10 train CE must equal the original
(9.0495→…, original curve in `training-results.json`). Exact equality or the exact difference is reported.

## 4. Measurements
Evaluation at updates 0, 10, 20, 50, 100: validation, fixed 16-doc subset (comparable with the original) and, for
full arms, the full train split — CE, perplexity, bits/byte, per-loop routing load, normalized entropy, max/min load,
experts below half-uniform and below 2%. Per update: LR, pre-clip gradient norm, per-expert gradient norms, train CE,
router load, L2 and relative update magnitude of stable (`gate/up/down`), plastic (`plastic_a/b`) and shared
parameters, cumulative/unique/repeated exposure, step tokens/s. Also end-to-end tokens/s (incl. diagnostics, eval,
generation), displacement from initialization, init-state SHA-256, per-checkpoint SHA-256 + finite + reload check
(`model-step-{10,20,50,100}.pt`, full `checkpoint.pt` at 100), actual infra cost from the Modal billing report
(primary source), job wall seconds, storage.
Generations: 6 fixed prompts, greedy argmax (pad/unk masked), 48 new tokens, steps 0/10/20/50/100 (prompts are
test-only strings, never corpus data). Diagnostic only; prompts are generic legislative boilerplate that may occur
in the corpus, so outputs cannot separate memorization from generalization.

Collapse indicator per loop (registered now): normalized routing entropy < 0.85, or any expert load < 2%, or any
expert load > 40%.

## 5. Extended smoke acceptance ESA-100 (new, separate from the original; applies to `full-f1` only)
PASS iff all hold at update 100: (a) all values finite and every expert received gradient on every update;
(b) no collapse indicator at any evaluation point; (c) fixed-subset CE reduction ≥ 20% vs update 0;
(d) validation CE reduction ≥ 10% vs update 0 and validation CE non-increasing across 10→20→50→100.
Thresholds are arbitrary conventions fixed in advance, not derived from theory.

## 6. What each outcome can and cannot support
1. Evidence of learning: held-out validation CE/bits-per-byte falling beyond run noise (deterministic; single seed).
2. Extended smoke acceptance: only the ESA-100 conditions above; does not retro-pass the original threshold.
3. Generalization: only to 8 held-out documents of one source family (GovInfo 118th Congress introduced bills);
   no claim beyond that distribution. A growing train–validation gap is reported as overfitting evidence.
4. Architectural superiority: NOT establishable here (one seed, one corpus, 100 updates, controls with fixed widths and
   no tuning). Control comparisons are descriptive.

## 7. Budget
Planned worst case for one launch (timeout 900 s, one A100-80GB, 2 CPU, 8 GiB): USD 0.7119 (`plan_sha256`
`0456e62e…`), expected ≈ USD 0.47; no new arm starts after estimated spend USD 0.55; per-arm guards 420 s / USD 0.30.
Storage ≈ 0.6 GiB. A failed launch is charged against the same USD 1.50; a second launch happens only if the total
metered cost of both stays under it. Actual cost is taken from the provider billing report, not from the estimate.
