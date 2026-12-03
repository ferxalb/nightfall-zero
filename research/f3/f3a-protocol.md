# F3-A pretraining protocol (PRE-REGISTRATION DRAFT — not launched, not authorized)

Status: written before any F3 training exists. It is bound to a corpus that is **not yet admitted or frozen** (approved corpus size is 0).
It becomes executable only after every pre-launch gate G0–G8 below passes and the owner signs a numeric cost cap. F1 stays canonical, OPT-05 stays
closed, RS01 is not supported (router and auxiliary loss are NOT modified), no RS02, no OPT-06. All numbers below that are labelled *measured* come from
`research/f2/rs01-20261203/results/**`; everything else is a design decision, not a finding.

## 1. Questions and explicit non-claims
Q1. Does Foundation F1 (variant E) learn language-model structure on a multidomain, family-split corpus beyond what train-fitted unigram/bigram/trigram statistics capture?
Q2. How does held-out loss change with unique token exposure, total supervised exposure and compute, overall and per domain?
Q3. How do the corrected neural controls (dense attention, GRU; RS01 initialisation rule) compare at matched exposure, updates and parameter count?
Non-claims: no architectural-superiority claim (3 seeds, unoptimised reference controls); no continual-learning, reasoning or specialisation claim from loss or routing;
plastic-path magnitudes are reported, not interpreted (H1–H3 stay untested); no retroactive requirement that the legal-corpus ESA-100 criterion (b) pass.

## 2. Fixed execution configuration (validated in F2/RS01; unchanged)
Foundation F1 variant E (5,575,944 parameters; shared router 256→8, 2 loops, top-1 dropless MoE, balance coefficient 0.01, plastic_a/plastic_b, tied embeddings, embed_std 0.02);
FP32, TF32 disabled, B=64, T=512, chunk 64, gradient accumulation 1, deterministic CUBLAS workspace `:4096:8`, `expert_backend=grouped`, `grouped_select=index`,
`grouped_layout=v2`, `temporal_backend=chunk_wy`, `loss_impl=ignore_index`. Optimiser: AdamW lr 1e-3 (router lr = global lr, i.e. the F1 reference, NOT RS01), betas (0.9, 0.95),
eps 1e-8, weight decay 0.1, global clip 1.0, linear warmup over 5 % of updates then cosine to 10 % of peak. **Initialise from scratch** (new tokenizer changes token identities);
no pretrained weights, adapters or distillation; no tools. All historical checkpoints are protected by hash exactly as in RS01 (`protected.json` pattern); no existing checkpoint is written.

## 3. Corpus and tokenizer inputs (all must exist before launch)
* Snapshot: frozen via `rina.data.snapshots.freeze_snapshot`, verified by `verify_snapshot`; training reads only `load_snapshot`. Family-aware, source-aware train/validation/test; the **test split is not read** by this protocol.
* Tokenizer: SentencePiece BPE, vocabulary 8192 (not changed), fitted **only** on the frozen train split (`rina.data.learning.tokenizer.fit`); round-trip and UTF-8 byte-partition gates as in F2; identity normalisation, byte fallback, UNK=0/PAD=1.
* "Unique tokens" = tokens of distinct, non-duplicate, admitted train documents. Re-reading the same document in epoch 2 does not add unique tokens. Reported separately: unique train supervised positions `U_u`, total supervised positions processed `S_total`, epochs `S_total / U_u`.
* Milestone sizes are experimental targets, not compute-optimal quantities: F3-A ≈ 4 M unique supervised train positions (this protocol), F3-B ≈ 40 M, F3-C ≈ 111.5 M (not in scope).

## 4. Seeds, arms, updates
* Three paired seeds (init and data order shared across arms): 20261210, 20261211, 20261212 (new; disjoint from F2 seeds). Budget permitting; if fewer fit, run the highest-priority complete comparison (see §9) and say so.
* Arms: **F1** (primary, priority 1); **dense attention** and **GRU** corrected controls (width from `controls.matched_dimensions`, embedding scale `0.32/sqrt(width)` and gates G1–G5 of RS01, re-checked on the new tokenizer before training); statistical baselines uniform, unigram, Witten-Bell bigram and trigram (CPU).
* Updates: **U = 1000** per neural arm (≈ 7–8 passes over F3-A at ≈ 32 k positions/update; the exact epoch count is computed from `U_u` and reported, not assumed). Identical schedule, optimiser, data order and updates across arms.
* Evaluation points (validation only, fixed pack): updates 0, 10, 20, 50, 100, 200, 300, 400, 500, 650, 800, 1000. **Original ESA-100 schedule** = {0, 10, 20, 50, 100}; the later points are additional and reported separately.

## 5. Measurements (diagnostics stay separate from optimiser updates and throughput, as in RS01)
Validation CE (supervised-token weighted), perplexity, UTF-8 bits per byte; per-source (hence per-domain) held-out CE/bpb with the same evaluator on fixed per-source strata; train CE; unique/total exposure counters; processed/valid/supervised/padding counts;
device-seconds per update and tokens/s (core step vs wall); routing per loop (hard entropy, load, minimum load, router logit RMS/max, margin) at every update 1–100 and every 10th update after; per-expert gradient norms (pre-clip); plastic_a / plastic_b gradient, update and displacement recorded separately.
ESA-100 indicators are **reported unchanged for the original schedule** and as a history over all later points; they are not an acceptance gate here. Checkpoints: final `checkpoint.pt` (hash-verified, reload-finite) per arm.

## 6. Pre-registered outcomes and decision rules (applied mechanically; no tuning after seeing results)
Let `CE_x` be validation CE at update 1000 (mean over seeds is reported with each seed's value).
* **L0 integrity (required for any statement):** finite losses/gradients for all 1000 updates; all experts receive gradient at least once per loop; no write to protected checkpoints; snapshot/tokenizer/config hashes match the authorization.
* **L1 learning:** F1 final CE ≤ 0.80 × its initial CE (≥ 20 % reduction) in every seed.
* **L2 beyond local statistics:** F1 `CE` below the train-fitted **bigram** CE on the same validation positions by ≥ 0.10 nats in 3 of 3 seeds ⇒ "beyond bigram supported"; otherwise "not supported". Same rule against the trigram is reported as a second, stricter statement.
* **L3 domain breadth:** number of domains (of four) where F1 final CE < that domain's bigram CE. Reported; no pass/fail threshold; no claim of uniform competence if any domain is above its unigram.
* **L4 exposure accounting:** CE and bpb versus `U_u`-normalised epochs, total supervised positions and device-seconds, per domain; train–validation gap reported at update 1000.
* **L5 controls:** paired per-seed differences (dense − F1, GRU − F1) for CE and bpb at equal updates/exposure, plus parameter counts and measured seconds. A statement of difference requires the same sign in 3 of 3 seeds **and** is still labelled descriptive; no superiority claim (reference implementations are unoptimised and untuned; 3 seeds).
* **Routing history:** per-loop collapse indicator counts (ESA-100 definitions: normalised entropy < 0.85, load < 2 %, load > 40 %) over the original schedule and over later points. The F2 failure of criterion (b) is not expected to be repaired by this protocol and is not a stopping rule; a *new* mechanism study would need its own pre-registration.
Failure of L1 or L0 ⇒ the run is investigated and reported, not repaired by unregistered changes.

## 7. Compute and cost ceiling (derived from measured F2-RS01 numbers; estimates until measured on the new corpus)
Measured in RS01 on A100-80GB, FP32, B64×T512: F1 loop wall 41 s per 100 updates (including per-update routing diagnostics and four evaluations), i.e. 0.41 s/update; dense control 0.93 s/update; GRU control 1.87 s/update
(per-fragment Python loops in the reference implementations). Metered Modal cost ≈ USD 0.000742 per job-second (USD 0.76893 for 1,035.9 job-seconds across tier 1 and tier 2).

| tier | arms | updates | est. job seconds | est. USD at 0.000742/s | **ceiling incl. startup/idle/storage (×1.35 + 0.10)** |
|---|---|---|---|---|---|
| 1 | F1 × 3 seeds | 1000 | 1,230 + eval ≈ 1,350 | 1.00 | **1.45** |
| 2 | dense × 3 seeds | 1000 | 2,790 + eval ≈ 2,900 | 2.15 | **3.00** |
| 3 | GRU × 3 seeds | 1000 | 5,610 + eval ≈ 5,800 | 4.30 | **5.90** |
| — | tokenizer fit, baselines, packing/determinism checks | — | CPU on GitHub Actions | 0 | **0** (no paid infrastructure) |

The full matrix is ≈ USD 7.45 expected and **≈ USD 10.35 ceiling**. The remaining F2 exposure (~USD 2.79) does not cover it and was authorised for RS01 only: **a new owner authorization with a numeric cap is required**;
nothing here is paid or launched. If the cap is smaller, run in priority order: tier 1 (F1 × 3, ceiling USD 1.45); then dense × 3; then GRU (or GRU at 1 seed, descriptive only, ceiling ≈ USD 2.0). Per-arm engine guards
(seconds and USD) and a Modal timeout must be bound in the plan digest as in RS01. A100-80GB only; CPU work never gets a GPU.

## 8. Pre-launch gates (all must be true; each is checkable from files)
G0 ≥ 3 independent source families and ≥ 3 prose domains admitted; at most 40 % of train bytes from any single source or domain (the design target in READINESS, a convention); held-out families present in validation and test for each domain.
G1 `verify_snapshot` passes; zero normalised/near-duplicate pairs spanning splits (scalable audit + the bounded exact audit when ≤ 5000 documents); contamination index status stated (internal 13-gram train↔held-out overlap measured; external benchmark contamination `not_run` unless references exist).
G2 tokenizer fitted on the train split only; zero unknown/pad tokens; exact round trip and byte-surface partition on every document; bytes/token per domain reported.
G3 baselines (unigram, bigram, trigram) computed on validation by `rina.training.f3_baselines`; their absolute CE/bpb are recorded before any neural result.
G4 deterministic packing check: two packings with the same seed are identical; supervised and processed counts reconcile with `U_u`.
G5 controls' init gates (RS01 G1–G5) pass on the new vocabulary distribution; Foundation initialisation unchanged.
G6 CI validation green (YAML, imports, authorization bindings, result serialisation incl. explicit `str()` for version objects, plan digests, protected-checkpoint map).
G7 signed owner authorization: plan digests, config digests, execution-source digests, snapshot and tokenizer hashes, numeric USD cap, `A100-80GB`.
G8 persistent storage decision for the snapshot/tokenizer/checkpoints (volume or artifact retention) is explicit; no corpus text in Git.

## 9. Reliability (from RS01, unchanged)
Result functions return a single JSON string; partial results preserved; a required arm that is incomplete fails explicitly; a result-transfer failure never triggers re-running a completed arm; write-once arm directories with completion markers.
