# F3-B1 continued pretraining — pre-registered protocol (DRAFT, UNSIGNED, NOT AUTHORIZED, nothing launched)

> **SUPERSEDED 2026-12-05 by `research/f3b1/protocol.md`** (corrected update-count rule, exposure-matched arms, disjointness proof). Kept unchanged below as history; do not sign this version.


Status of 2026-12-03. Scope: language-model quality of the **unchanged** Genesis architecture. Preserved and not reopened: F3-A L0/L1 pass 3/3, L2 bigram supported, L2 trigram not supported, ESA-100 historical criteria failed in all seeds, greedy generation degenerate (repetition: mean distinct-bigram fraction 0.27–0.30, token agreement with the validation continuation 1.2–2.6 %), memory and plastic-residual interventions successful (`research/f3b/eval-results/paired-report.json`, commit 82d9967).

Fixed (no change allowed in this experiment): architecture and config of F1 variant E (5,575,944 parameters), router (no intervention), expert count, plastic rank, BPE-8192 tokenizer (SHA-256 `29302e67…`, token identities), FP32/TF32 off, B64 × T512, chunk 64, AdamW betas (0.9, 0.95), eps 1e-8, weight decay 0.1, clip 1.0, balance coefficient 0.01, router lr = global lr. No OPT-06, no RS02, no new dependency, no synthetic text, no Hugging Face checkpoint backup (owner decision), no automatic merge.

## 1. Starting points (never modified)
The three F3-A final checkpoints (seeds 20261210/11/12) on the Modal volume `nz-checkpoints`, SHA-256 `d9364413…`, `a36bdd03…`, `caabb869…` (`research/f3a/analysis.json::checkpoint_sha256`). They are listed in the run's `protected.json` and hashed before and after (gate G0/G9). Continuation reads them only through `torch.load` into memory; outputs go to a **new** directory and a new tag (`f3b1-<date>/<arm>/`), never to an F3-A path.

## 2. Optimizer-state policy: RESET (weights only)
Restored: model parameters (including plastic/stable state exactly as saved). **Not restored:** AdamW first/second moments and per-parameter step counts, the LR-scheduler state, the CPU/CUDA RNG state, the data cursor. Reason: the saved state belongs to the end of a cosine decay (lr = 0.1 × peak) on a different, smaller distribution, with moments tuned to F3-A's 4.9-pass regime; carrying them into a new mixture would be an unmeasured choice. Restoring the optimizer is **not** part of this protocol and is not claimed to be inferior (no matched ablation is registered); it is listed under open questions. The checkpoint's saved optimizer is left untouched on disk.

## 3. Learning-rate schedule (fixed before any run; no search)
Linear warmup 50 updates from 0 to peak, cosine to 0.1 × peak at the last update (the F3-A shape, `rina.training.rs01.make_schedule`), **peak 5e-4** (half of F3-A's 1e-3: the model is already at a fitted point and the warm restart is deliberate but bounded). Same schedule for every arm. No learning-rate tuning; if the pre-registered abort rule fires (G6) the run is reported as failed, not retried with another lr.

## 4. Data, sampling, and exposure accounting
* **Old pool** = F3-A train split (6,659,600 unique supervised positions, snapshot `1c148df3…`). **New pool** = train split of the newly frozen F3-B snapshot (documents admitted after human review; `N_new` unique supervised positions, known only after freeze). Splits are stable: no document that was in F3-A validation/test moves to train.
* **Batch composition** (constant, 64 rows): **48 rows from the new pool, 16 from the old pool** (75 % / 25 % of rows). Each pool is traversed in seeded permutations, no row repeats within a pool epoch (`rina.training.f3b_mix.plan`, plan hash recorded in the manifest). Old-pool replay limits forgetting on the common reference; the 75 % is a registered choice, not an estimate of anything.
* **Number of updates** `U = clamp(floor(2.0 × N_new / (48 × 512)), 500, 1000)` so the new pool is seen at most ≈ 2 times (F3-A saw its pool 4.9 times and its probe-vs-validation gap was 0.44–0.46 nats). Only `N_new` from the frozen snapshot enters; the formula is fixed now.
* **Accounting per update and per arm** (`f3b_mix.account`): supervised exposures from the new and old pool, unique new/old positions seen (distinct packed rows), repeated exposures, passes over each pool, and **lineage cumulative exposure** = 32,655,054 (F3-A, seed-specific values in `analysis.json`) + continuation exposures. Duplicated exposure is never counted as unique. Reported unique-admitted corpus size is `6,659,600 + N_new`, never the exposure count.

## 5. Matched design — required before any "continuation vs fresh" statement
Per seed (3 seeds, same `init_seed`/`data_seed` as F3-A), three arms with identical hyper-parameters except where stated:
| arm | init | data | updates | cumulative lineage exposure |
|---|---|---|---|---|
| **C-mix** | F3-A final weights (optimizer reset) | 48 new + 16 old rows | `U` | F3-A + U·32,768 |
| **C-old** (control: more steps, no new data) | F3-A final weights (optimizer reset) | old pool only (`new_per_batch=0`) | `U` | same as C-mix |
| **F-mix** (fresh) | random init (F3-A seed) | same 48 + 16 mixture | `1000 + U`, F3-A schedule shape, peak 1e-3 | same as C-mix |

C-mix − C-old isolates the value of new data given continuation; C-mix − F-mix compares continuation with fresh initialization **at equal cumulative supervised exposure**. Without F-mix and C-old completed on the same snapshot, the report may say nothing about superiority of continuation. With n = 3 seeds the report is descriptive (paired differences per seed, no p-values, no claim of significance); negative or null outcomes are reported.

## 6. Validation references (never trained on, never used for selection)
1. **Common reference: the F3-A validation set** (fixed pack, `eval_set` of F3-A, 1,283 rows; CE per domain, bits/byte), reported at the start of every arm (continuation start must reproduce the F3-A final CE within 2e-3 nats, gate G1) and at updates 100, 200, …, U. Comparable across F3-A, C-mix, C-old, F-mix.
2. **New held-out validation families** from the F3-B corpus: families assigned to validation by the existing source- and family-aware rule against the full admitted set, after 13-gram leakage isolation against the whole train set (SUMMARY.md procedure); contains no F3-A document. Reported in the same form, plus per-domain and per-source CE. Reported **separately** because F3-A models have never seen that distribution; a continuation advantage there is expected and is not evidence of better language modelling by itself.
3. The test split is not loaded; no checkpoint selection (the last update is the only checkpoint).

## 7. Gates and abort rules (any failure is reported, not repaired by changing the protocol)
G0 checkpoint file SHA-256 equals F3-A record · G1 start CE reproduces · G2 snapshot read only through `load_snapshot`, new snapshot verified by `verified_rows_scalable` · G3 tokenizer SHA-256 equal and 0 unknown tokens on new train · G4 plan hash equals the manifest · G5 exposure accounting equals the plan · G6 **abort** if training loss is non-finite or exceeds the starting CE + 1.0 nat after warmup · G7 per-arm `status.json`, `integrity.json` (checkpoint SHA-256 bound to snapshot id, tokenizer hash, config, seed) · G8 generated text (if any) `corpus_eligible: false` · G9 F3-A checkpoints re-hashed unchanged after the run.

## 8. Cost and authorization
No paid job is authorized. Training is compute-trivial relative to acquisition: F3-A trained 1,000 updates in 139–189 s of A100-80GB per seed; 9 runs of ≤ 2,000 updates is on the order of tens of minutes (estimate by scaling those measured times, **not** a measured F3-B figure). The binding cost cap and plan digest follow the existing `infra/modal/plan.py::require_authorization` and f3a/f3eval plan pattern and are produced only when the owner asks for a launch; GPU id `A100-80GB`, region `us`, no substitution, no Hugging Face upload. Launch would reuse the existing GitHub Actions + Modal-secret path (`.github/workflows/f3eval.yml`), with no new credential request.

## 9. Prerequisites still open
(a) human review + signed rules + freeze of F3-B documents (`research/f3b/acquisition-status.md`); (b) the F3-B runner (mixed pool loader reusing `rina.training.f3a`, not yet written; `f3b_mix` fixes the sampling and accounting); (c) owner signature of this protocol and a cost authorization.

## 10. Open questions (not decided here)
Optimizer restoration as an ablation; peak lr other than 5e-4; replay ratio other than 75/25; whether the narrative-heavy F3-A mix (40.5 % of train tokens) should be down-weighted in the old pool. Each would be a separate registered arm, not a post-hoc change.
