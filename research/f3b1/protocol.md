> **Amendment 1 (`amendment-1.md`) reduces the initial run to C-mix and C-old (3 seeds) + sampling diagnostics; §8 figures below are the superseded five-arm estimate.**

# F3-B1 continued pretraining — corrected protocol (DRAFT, UNSIGNED, NOT AUTHORIZED, nothing launched)

Supersedes `research/f3b/continuation-protocol.md` (kept unchanged as history). Status 2026-12-05. Scope: language-model quality of the **unchanged** Genesis architecture. Preserved and not reopened: F3-A results and the capability evaluation of commit 82d9967 (degenerate greedy generation, failed historical ESA-100, successful memory/plastic-residual interventions).

Fixed (no change in this experiment): Foundation F1 variant E (5,575,944 parameters), router, experts, plastic rank, BPE-8192 tokenizer (SHA-256 `29302e67…`), FP32/TF32 off, B64 × T512, AdamW betas (0.9, 0.95), eps 1e-8, weight decay 0.1, clip 1.0, balance 0.01, router lr = global lr, optimizer **reset** at every phase start (weights only restored), peak lr 5e-4 and 50 warmup updates for continuation, 48 new + 16 historical rows per batch. No OPT-06, no RS02, no new dependency, no synthetic data, no checkpoint upload (owner decision), no automatic merge.

Code: `src/rina/training/f3b_mix.py` (sampling plan, exposure accounting), `f3b1_design.py` (arms, matching, disjointness proof, configs), `f3b1.py` (runner reusing the F3-A engine: `rs01`, `f3a.EvalSet/evaluate_f3/F3StepRunner`, `fast`, `pack`), `infra/modal/f3b1{,_plan}.py`. CPU tests use test-only tensors/strings; the CUDA path is untested.

## 0. Preconditions (none satisfied today; admitted new documents: 0)
Human review + signed rules + frozen F3-B snapshot (verified by `load_snapshot`/`verified_rows`) staged in `nz-snapshots`; Corpus Intelligence integration manifest (section 9). Only then can `N_new` and the arms be computed. Nothing here approves or admits data.

## 1. Pools and disjointness proof (requirement 1)
Old pool = F3-A train split (snapshot `1c148df3…`, 6,659,600 unique supervised positions). New pool = train split of the new frozen snapshot. `f3b1_design.prove_pools_disjoint` runs in the CPU preflight on **all train and validation documents of both snapshots** (the test split is never loaded) and must find: no shared `document_id`; no shared content hash (SHA-256 of the curated text and the recorded `curated_sha256`); no normalised-exact duplicate pair and no near-duplicate pair (Jaccard ≥ 0.8, MinHash-LSH candidates verified exactly, `rina.data.scale.audit`). Any hit raises and stops the experiment; the report (counts, LSH parameters, oversize buckets) is hashed into every arm config (`pool_disjointness_sha256`). Limitation recorded in the report: LSH recall is not guaranteed below Jaccard ≈ 0.6; this is the registered duplicate audit, not a proof of zero semantic overlap. The runner re-checks identity overlap among the four splits it loads.

## 2. Update count that respects the new-data bound (requirement 2)
`choose_updates`: the largest `U ≤ 1000` whose **realized** new-pool exposure (actual supervised counts of the rows the plan draws, from the seeded plan itself) is ≤ 2.0 passes over the new pool. There is no floor override: if even 500 updates would exceed 2.0 passes (new pool smaller than about 6.5 M positions at 48 rows/update), the protocol raises `ProtocolNotApplicable` and the experiment is **not run** at that corpus size (a smaller bound or ratio is a new registered protocol, not an in-place relaxation). The previous formula `clamp(…, 500, 1000)` could exceed the bound for small corpora and is withdrawn.

## 3. Arms with matched supervised exposure (requirements 3 and 4)
Per seed (20261210/11/12, the F3-A `init_seed`/`data_seed`). Exposure = supervised target positions actually drawn (not updates, not rows). The design computes each arm's expected exposure from the plan before any run and gates it:

| arm | init | schedule | new rows | purpose |
|---|---|---|---|---|
| **C-mix** | F3-A final weights | 50 warmup, cosine, peak 5e-4, `U` updates | 48/batch | the continuation under test |
| **C-old** | F3-A final weights | same | 0 (old pool only), updates chosen so total exposure ≈ C-mix | what extra steps/restart alone give: isolates new data |
| **F-short** | random | same as C-mix (peak 5e-4, `U`) | 48/batch | initialization/history alone, identical data and schedule to C-mix: isolates what the F3-A phase contributed |
| **F-spread** | random | F3-A schedule (peak 1e-3, one cosine) over `T ≈ 1000+U` updates | the same total new rows as C-mix, spread uniformly (Bresenham) | fresh initialization at equal lineage exposure and equal new-data exposure |
| **F-restart** | random | phase 1 = F3-A schedule (1000 updates, peak 1e-3), phase 2 = C-mix schedule (peak 5e-4, warm restart), optimizer reset between | identical data plan to F-spread (same plan hash, new rows spread over all updates) | isolates the warm-restart learning-rate schedule: same data and exposure as F-spread, only the schedule differs |

`T` is found by bisection so the fresh arms' lineage exposure equals F3-A's recorded exposure for the seed + C-mix's continuation exposure within one mean update of exposure (gate); the new-pool exposure of F-spread/F-restart equals C-mix's exactly (same row stream, same count). Gates (`design['gates']`) are recorded, not repaired. Comparisons permitted, each isolating one factor: C-mix − C-old (new data), C-mix − F-short (F3-A initialization/history at identical schedule and data), F-restart − F-spread (learning-rate schedule/warm restart at an identical data plan), C-mix − F-restart (F3-A weights versus a fresh model under the same two-phase schedule; the data plans differ, so this contrast is descriptive), C-mix − F-spread (total continuation vs fresh). Claiming "continuation is better than fresh initialization" requires C-mix − F-spread **and** the factor arms above on the same snapshot; with n = 3 seeds the report is descriptive (paired differences, no p-values); null/negative results are reported. `unique admitted corpus size = 6,659,600 + N_new`, never exposure.

## 4. Validation (requirement 5)
`f3a_validation` = the original F3-A validation split (1,283 rows, unchanged pack): CE per domain and bits/byte at step 0 (continuation start must reproduce the F3-A final CE within 2e-3, gate G1), every 100 updates and the final update. `f3b_validation` = held-out validation families of the new snapshot (assigned by the source- and family-aware rule against the full admitted set, after leakage isolation; contains no F3-A document); reported separately because F3-A models never saw that distribution. The test split is never loaded; no checkpoint selection (last update only). Domain maps are built per set so a domain absent from one set does not enter its metrics.

## 5. Evidence location (requirement 6)
All F3-B evidence is new and append-only: `research/f3b/` (acquisition, `processing-<tag>/` from `scripts/f3b_process.py`, which refuses an existing directory and the hash-pinned `research/f3/corpus-20261203/`), `research/f3b1/` (this protocol, `preflight/`, `results/<tag>/`, authorization drafts), `configs/f3b1/<tag>/`, volume `nz-f3b1` path `rina-f3b1-<tag>/` (created with `exist_ok=False`). Nothing under `research/f3/`, `research/f3a/`, the F3-A checkpoint path or the F3-A snapshot is written.

## 6. Gates and abort rules
G0 F3-A checkpoint SHA-256 equals the committed record · G1 start CE reproduces · G2 snapshots read only through `fast.verified_rows`/`load_snapshot` · G3 tokenizer manifest SHA-256 equal · G4 plan hash equals the config · G5 exposure accounting (new/old exposures, unique rows) equals the plan · G6 abort if the training loss is non-finite or, for continuation arms, exceeds the start CE + 1.0 nat after warmup (reported, not retried with another lr) · G7 per-arm `integrity.json` binds checkpoint SHA-256 to both snapshot ids, tokenizer hash, config hash, seed, init-checkpoint hash · G8 generated text `corpus_eligible: false` · G9 F3-A checkpoints re-hashed unchanged after each seed job.

## 7. GPU session (requirement 7): training + nucleus-sampling diagnostic
Stage A (CPU preflight, authorization action `f3b1-preflight`): pools, disjointness, design, configs (`infra/modal/f3b1.py::preflight_run`). Stage B (action `f3b1-continuation`): one A100-80GB job per seed (five arms each) and one inference-only **sampling job** that runs the registered diagnostic (`research/f3b/sampling-protocol.md`: T 0.8, top-p 0.95, no repetition penalty, seeds 20261301–05, same 12 prompts, 128 new tokens, two runs identical) on the three F3-A checkpoints and the three C-mix checkpoints, plus the greedy study on each, and writes the blinded rating sheet and separate key to the volume. Text stays on the private volume; Git receives metrics and hashes.

## 8. Cost (estimates, not measurements of F3-B)
Basis: F3-A measured 138.8–188.7 s per 1,000 updates (two evaluation sets, 12 evaluation points); arms total ≤ 7,000 updates per seed; setup/tokenization 240 s; sampling is not measured. A100-80GB 0.000747 USD/s, region `us` multiplier 1.15, storage reserve 0.05. Computed by `infra/modal/f3b1_plan.py::budget_report` (digest-bound):

| stage | estimated | maximum (all timeouts hit) | proposed limit |
|---|---|---|---|
| preflight (CPU) | USD 0.08 | USD 0.16 | USD 0.50 |
| training ×3 + sampling (GPU) | USD 6.11 | USD 9.38 | USD 10.00 |

`require_plan_approval` refuses unless the owner approval binds action, owner, approver/date, every plan digest, execution-source digests, config digests, F3-A checkpoint records, both snapshot ids and manifests and the exact limit, and the worst case fits the limit. Launch uses GitHub Actions + the existing Modal secrets (`.github/workflows/f3b1.yml`), no new credential, no Hugging Face upload.

## 9. Integration with the Corpus Intelligence agent
Immutable, content-addressed manifests (`scripts/f3b_manifest.py`) only; no shared manifest is overwritten. Details and the five prepared programming-documentation sources: `research/f3b/integration.md`.

## 10. Open questions (not decided here)
Optimizer restoration as an ablation; other peak lr or replay ratio; down-weighting the narrative-heavy F3-A mix. Each would be a separately registered arm.
