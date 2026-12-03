# F2-RS01 — Router stability and fair controls: pre-registered protocol (committed BEFORE any execution)

Date: 2026-12-03. Owner authorization: the F2-RS01 task message of 2026-12-03 (`authorization.json`): maximum additional
exposure USD 2.00 out of the remaining F2 budget (~USD 3.62), counting startup, idle time, storage and compute; A100-80GB
only; GPU work only on A100-80GB, CPU work never on a GPU; no local tests (all verification runs in GitHub Actions).
Nothing in `research/f2/dynamics-20261203/` is edited, and no existing checkpoint is opened for writing.

## 0. Preserved evidence and scope

- ESA-100 **failed** for `full-f1` on criterion (b) (routing-collapse indicator at update 20, transient). That verdict,
  its thresholds and `original-smoke-acceptance.json` are frozen; this experiment does not re-score or relax them.
- Learning is established (validation CE 9.055 -> 5.806 in 100 updates, held-out). Not reopened.
- Not reopened / not touched: OPT-05, Foundation F1 architecture and initialization (`embed_std=0.02`), the router
  function (softmax over 8 logits, top-1, probability-weighted expert output), the auxiliary balance coefficient (0.01),
  `research/foundation/f1/`. Not introduced: router z-loss, OPT-06, tools, new dependencies, BF16/TF32, any synthetic or
  expanded corpus, pretrained weights or distillation. H1–H3 (`research/hypotheses.md`) are **not** tested here and stay
  reserved for dedicated experiments.

## 1. Corrected controls

Defect (committed evidence): `rina.training.controls.Control` ties an N(0,1) embedding to the output (and the dense control
adds an N(0,1) positional table), giving initial validation CE 60.51 (GRU) and 199.94 (dense) against ln 8192 = 9.011 and
9.055 for the Foundation. Those "reductions" measure recovery from a mis-scaled start.

Correction, isolated in `rina/training/rs01_controls.py` (`controls.py` and the Foundation stay byte-identical):

- logits = RMSNorm(h) E^T with unit-RMS RMSNorm output, so for E_vi ~ N(0, s^2) the initial logit RMS is s*sqrt(width).
  Foundation: s = 0.02, width 256 -> 0.32. Every control uses s = 0.32 / sqrt(width): GRU (width 252) 0.020158,
  dense (width 292) 0.018726. This accounts for the tied embedding and for the width difference.
- the (untied) dense positional table uses the same s (instead of N(0,1), 50x too large against token identity).
- all other weights keep library defaults (as the Foundation does for its Linear layers); parameter counts are unchanged
  (5,576,028 GRU, 5,575,959 dense; tested equal to the old controls).

**Pre-registered numerical acceptance bounds** (checked on the first training batch and on validation at update 0; a control
that violates any bound is NOT trained: status `init_gate_failed`; no tolerance is relaxed afterwards). F1 = the same-seed
Foundation measured in the same container with the same code.

| id | quantity | accepted range |
|---|---|---|
| G1 | validation CE at update 0 | [ln 8192 − 0.05, ln 8192 + 0.15] = [8.9609, 9.1609] |
| G2 | validation CE − F1 validation CE | within ±0.10 nats |
| G3a | initial logit RMS (valid positions, all 8192 logits) | [0.25, 0.40] (analytic expectation 0.32) |
| G3b | logit RMS / F1 logit RMS | [0.80, 1.25] |
| G4 | max abs logit | ≤ max(2.0, 1.5 × F1 max abs logit) |
| G5 | pre-clip global gradient norm on the first batch / F1's | [0.2, 5.0] |

Before any GPU allocation the same code is run on CPU in CI with random test tokens (never a corpus): both corrected
controls must pass G1–G5 against the Foundation (batch CE standing in for validation CE), and the OLD controls must fail
them (this verifies the gate detects the original defect).

## 2. Router stability experiment (priority 1)

Arms (Foundation F1, variant E, 5,575,944 parameters, B64, T512, chunk 64, accumulation 1, FP32, TF32 off, deterministic
algorithms, AdamW wd 0.1, betas (0.9, 0.95), clip 1.0, balance 0.01, warmup 20 -> cosine to 0.1× at update 100, 100
updates, frozen snapshot `711252cc…`, tokenizer `tokenizer-bpe-final1`):

| arm | global peak lr | router peak lr |
|---|---|---|
| `f1ref-s<seed>` (F1 reference) | 1e-3 | 1e-3 |
| `f1rs01-s<seed>` (F1-RS01) | 1e-3 | 5e-4 |

Only the router weight (`router.weight`) has the different peak; the schedule multiplier is shared; weight decay is the
same coefficient (decoupled: lr × wd, so the router's decay per update is also halved — a consequence of the lr, recorded,
not a separate change). Router function, top-1 semantics, balance coefficient and architecture are unchanged.

Seeds: three paired seeds 20261202, 20261203, 20261204. `init_seed = data_seed = seed` per pair (identical initial
parameters — verified by SHA-256 — and identical data order — verified by SHA-256 of the epoch-0 row order — in both arms
of a pair). The fixed 16-document evaluation subset uses seed 20261202 for all arms (it is a fixed evaluation set, not part
of the pairing). Pairs are run in seed order so that complete pairs exist first.

**Reuse of the existing reference result (seed 20261202).** Execution equivalence cannot be assumed (new runner, new image
tag, router-group optimizer, extra no-grad diagnostic passes) and measurement equivalence does not hold (the committed
record has no router logit/probability/gradient-decomposition measurements, and its per-expert gradient norms were taken
after clipping). Therefore `f1ref-s20261202` is **re-run** with the full RS01 measurements (about USD 0.06) and compared
bitwise with the committed launch-2 record: init-state hash `3eb00f4f…`, all 100 train CE values, validation / subset /
full-train CE at updates 0/10/20/50/100. Equal -> execution equivalence is established empirically and the committed record
is confirmed; unequal -> the exact differences are reported and only the new run is used for paired comparisons.

Measurements (diagnostics are separate passes: a no-grad forward before each optimizer step for per-loop router
statistics, `autograd.grad` passes at selected updates; neither touches `.grad`, the optimizer, the parameters or any RNG;
timed-step throughput excludes in-step gradient statistics; a unit test checks the instrumented loop is bitwise identical
to plain `train_step` + clipping):

- every update, per loop (loop 0 / loop 1): router logit RMS and max |logit|; top-1/top-2 probability margin (mean, and
  fractions < 0.05 / < 0.01) and logit margin; softmax entropy (nats, normalized); hard routing entropy and expert load
  (valid tokens); mean probability per expert; balance statistic; training-batch load from the training forward
  (collapse indicator, as in the registered rule).
- every update: global pre-clip gradient norm, clip scale, router gradient norm and per-expert (row) norms, per-expert
  (FFN) gradient norms (pre-clip), router update L2/relative, displacement; absolute and relative gradient norm, update
  and displacement of every group (shared, router, stable, plastic_a, plastic_b).
- at updates 1, 5, 10, 15, 20, 25, 30, 35, 40, 50, 75, 100 (before the step): per-loop and total contribution of the
  language-model CE and of 0.01 × balance to the router-weight gradient (norms, ratio, cosine, per-expert rows); the sum
  must equal the training router gradient (unit-tested; also checked against the in-step value).
- CE, perplexity, bits-per-byte, expert utilization at the **original evaluation schedule** (updates 0, 10, 20, 50, 100;
  validation, fixed 16-document train subset, full train split) — the only points to which ESA-100 applies; and at
  **additional diagnostic points** (updates 5, 15, 25, 30, 35, 40, 60, 75; validation only), reported separately and never
  used in the ESA-100 verdict.

**ESA-100, unchanged** (evaluated on the original schedule): (a) all values finite and every expert received gradient on
every update; (b) no collapse indicator (normalized entropy < 0.85, or any expert load < 2 %, or any > 40 %) at any
evaluation point; (c) fixed-subset CE reduction ≥ 20 %; (d) validation CE reduction ≥ 10 % and non-increasing across
10 → 20 → 50 → 100. Collapse indicators at additional points and during training updates are reported as diagnostics.

**Decision rule (registered; entropy alone never selects a configuration).** Learning quality is the paired difference
Δ = validation CE(F1-RS01) − validation CE(F1 reference) at update 100, and the same at updates 20 and 50. A learning-
quality tolerance of **0.05 nats** (≈ 0.9 % of the final CE; a convention, not derived from theory) is fixed now.
- *Supported*: F1-RS01 satisfies ESA-100 in all three seeds AND mean Δ(100) ≤ +0.05 AND no seed has Δ(100) > +0.10.
- *Trade-off*: routing indicators improve (fewer collapse flags in updates 10–35 and at original points) but mean Δ(100) > +0.05.
- *Not supported*: otherwise (including routing improvement with no ESA-100 pass).
The reference arm's ESA-100 outcome per seed is reported as measured (a pass in another seed is an informative result).
Three paired seeds support a descriptive statement only; no significance claim.

## 3. Fair control comparison (priority 2; one complete comparison or none)

Controls: GRU (hidden 926, width 252) and dense attention (width 292, hidden 4599), corrected initialization, trained on the
SAME data order (`data_seed` = F1 seed, seeds 20261202 and 20261203), the same 100 updates, schedule, optimizer
hyperparameters (peak lr 1e-3, no per-architecture tuning), loss and batch; supervised exposure per update is identical by
construction (packing does not depend on the model); parameter counts within 0.002 % of 5,575,944. Evaluation at updates 0,
10, 20, 50, 100 on validation and the fixed subset (full train split at 0 and 100). The F1 reference arms of the same seeds
are the comparison. Absolute validation CE and bits-per-byte are reported with the same byte attribution.

Baselines fitted **exclusively on the training split** (CPU, `rs01_ngram.py`): empirical unigram (add-a) and Witten-Bell
smoothed bigram, smoothing `a` chosen on 10 % held-out TRAIN documents then refit on all train documents; validation CE and
bits-per-byte on the identical validation rows; train in-sample reported for context; uniform ln 8192 reference.

No claim of architectural superiority is made from fewer than three seeds, from an untuned comparison, or from reference
implementations (the per-fragment Python loops of the controls make wall time/throughput non-comparable; reported as
measured, not interpreted). Single-seed neural-vs-baseline statements are descriptive only.

## 4. Plasticity diagnostics

`plastic_a` and `plastic_b` are recorded as separate groups (`plastic_b` starts exactly at zero, so its relative quantities
are `null` while the norm is 0). Reported: absolute and relative gradient norms, parameter displacement, update magnitudes,
per update. Larger updates are **not** evidence of continual-learning capability; no plastic/stable schedule exists in F1
(H1–H3 untestable here) and none is introduced.

## 5. Budget and execution plan

Plans (`infra/modal/rs01_plan.py`, digests bound in `authorization.json`): tier 1 (6 F1 arms, 1× A100-80GB, timeout 700 s),
tier 2 (4 control arms + 2 same-seed F1 initial-statistics comparators, 1× A100-80GB, timeout 1200 s), CPU baselines
(timeout 300 s), CPU checkpoint-integrity pass (timeout 300 s). Worst case of the whole matrix (all timeouts + startup
allowances + 1 GiB-month storage reserve) **USD 1.719** ≤ 2.00; expected ≈ 1.11. Because the worst case fits, the whole
registered matrix is launched; priority is enforced by order: tier 1 first, tier 2 only if tier 1 is complete (verified from
volume evidence), both before any claim. Per-arm engine guards (200 s / USD 0.16 F1, 340 s / USD 0.27 controls); a new arm
does not start if its worst case would end past the provider timeout (it is then reported `not_started`, and the launcher
fails explicitly). Actual cost is taken from the Modal billing report (primary source) for app `nightfall-zero-rs01`.

## 6. Checkpoint protection and integrity

New outputs only under `rina-rs01-20261203/` on `nz-checkpoints` (final `checkpoint.pt` per arm). Protected: the first
checkpoint (`9379d0ca…d818`) and all 20 files of the dynamics experiment (hashes from `integrity.json`, listed in
`configs/f2/rs01-20261203/protected.json`): re-hashed inside every GPU job before and after, and in a final CPU pass; a
mismatch fails the job. Each new checkpoint is reloaded, checked finite and compared with the live state.

## 7. Execution reliability (registered)

- `torch.__version__` (a `TorchVersion`, a `str` subclass) is converted with `str()` explicitly everywhere it is recorded;
  remote functions return ONE plain JSON string built by `serialize_result` (only JSON-native values; verified by CI).
- Before any GPU allocation CI runs: YAML validation of all workflows, ruff on the new files, unit tests (CPU), imports of every
  module, authorization/plan/config/source bindings, result-serialization check, init-gate check on CPU, and a check that no
  active duplicate Modal app exists.
- Evidence is written to the volume and committed after EVERY arm; arm directories are write-once; a `completed` arm is
  never rerun (a result-transfer failure triggers only a volume fetch); an incomplete arm directory is renamed aside, not
  deleted. The launcher exits nonzero when a required arm is not `completed`.
- The workflow fetches evidence from the volume regardless of the launcher's exit status, then verifies matrix completeness
  and fails explicitly for any incomplete required arm.

## 8. Interpretation limits

One corpus, one source family, 100 updates, 8 validation documents; three F1 seeds, two control seeds. Held-out gains early
in training from a near-uniform start are consistent with learning token and format frequencies; the unigram/bigram
baselines exist precisely to put absolute CE in context. No claim about generalization beyond the validation distribution.
