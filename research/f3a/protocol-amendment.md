# F3-A pre-execution amendment (recorded 2026-12-03, before any F3-A training exists)

Amends `research/f3/f3a-protocol.md` (the pre-registration draft) without replacing it. Nothing below was chosen after seeing a
neural result: no F3-A training had run when this was written. The original decision rules L0-L4 are unchanged.

## 1. Scope (owner authorization of 2026-12-03, recorded verbatim in `authorization.json`)
* **F1 only.** Three registered seeds 20261210, 20261211, 20261212; 1,000 optimizer updates per seed; combined additional
  infrastructure budget **USD 3.00** (startup, idle, storage, evaluations, execution).
* **Deferred:** dense and GRU arms, and therefore rule **L5** (neural-control comparison) and protocol gate G5 (control
  initialisation). F1 initialisation is checked in CI (`ci_init_report.py`) and at update 0 of every arm.
* Unchanged: no architecture change, no new optimisation milestone, no new data, no synthetic data, no pretrained
  weights/distillation, no tools, no OPT-05, no RS02, no router change (router lr = global lr, balance 0.01).
* The **test split is never read** (the F3-A loader refuses it) and is not used for selection, optimisation or LM evaluation.

## 2. Fixed configuration (as registered)
Foundation F1 variant E, 5,575,944 parameters, grouped index/v2 dispatch, chunk WY temporal backend, ignore-index loss, B64 x T512,
chunk 64, accumulation 1, FP32 with TF32 disabled, deterministic CUBLAS (`:4096:8`), AdamW (betas 0.9/0.95, eps 1e-8, weight decay
0.1, clip 1.0), peak lr 1e-3, 50 warmup updates (5 % of 1,000), cosine to 0.1 x peak, A100-80GB, initialised independently from scratch
per seed (`init_seed = data_seed = seed`). One GPU job runs the three arms sequentially in the order of the seeds; no retries.

## 3. Changes of method that this amendment records (all before execution)
1. **Evaluation sets.** Validation = the fixed full validation pack (1,283 rows, 655,450 supervised positions, 2,566,377 target bytes).
   The RS01 "full-train" evaluation (13,035 rows) is replaced by a fixed **stratified 16-document train probe** (4 documents per domain,
   620,612 supervised positions, chosen by hash order with seed 20261202). Train-validation gap = probe CE vs validation CE at the
   same update, plus the mean training CE of the last 50 updates. The key name `train_subset16` is kept so the ESA-100 code is unchanged.
2. **Per-domain attribution.** CE, perplexity and bits/byte are computed exactly per domain (each source maps to exactly one domain
   here); the per-domain targets and bytes add up to the packed totals (checked at evaluator construction and every evaluation).
3. **Diagnostic cadence (as registered in section 5):** per-loop router statistics at updates 1-100 and every 10th update after; gradient,
   plasticity and expert-gradient records at every update.
4. **Evaluation points:** 0, 10, 20, 50, 100 (**original ESA-100 schedule, unchanged**) and 200, 300, 400, 500, 650, 800, 1,000 (additional).
5. **Loader.** `rina.data.learning.fast.verified_rows` performs every check of `packing.rows` except the quadratic near-duplicate audit
   (about 290 s per call). That audit is bound to the unchanged snapshot id and was measured twice (0 pairs >= 0.8 spanning splits;
   `research/f3/corpus-20261203/frozen/README.md`); repeating it inside a paid job would spend budget on an unchanged input.
   A memoising tokenizer returns identical results and computes each document once. Both are in `src/rina/data/learning/fast.py`.
6. **Execution location.** The GPU function is pinned to Modal's broad region `us` (price multiplier 1.15, primary source
   `modal.com/docs/guide/region-selection`) and refuses to start unless `MODAL_REGION` begins with `us`.

## 4. Decision rules (L0-L4 unchanged; thresholds fixed here from the committed full-precision baselines)
Validation baselines (fit on train only; `research/f3/corpus-20261203/frozen/baselines-validation.json`): uniform 9.010913347279288, unigram
7.615508643120615, **bigram 5.538146986269641**, **trigram 5.22722234397361** nats (bits/byte 3.3202, 2.8060, 2.0406, 1.9260).
* **L0** finite losses and gradients for all 1,000 updates; every expert receives gradient at least once per loop each update; no protected checkpoint written;
  snapshot/tokenizer/config hashes match the authorization.
* **L1** final CE <= 0.80 x initial CE in every seed.
* **L2** final CE <= 5.538146986269641 - 0.10 = 5.438146986269641 in 3 of 3 seeds => "beyond bigram supported"; otherwise "not supported".
  The same rule against 5.22722234397361 is reported as the stricter second statement.
* **L3** number of domains (of four) where the final per-domain CE is below that domain's bigram CE (per-domain baselines in the same file). Reported, no threshold.
* **L4** CE and bits/byte against exposure (unique vs repeated supervised positions, total positions, device-seconds), per domain; train-validation gap at update 1,000.
* **L5** deferred. **ESA-100:** the F2 failures (criterion (b) in the legal-corpus runs) are preserved as recorded and are not reinterpreted as passed; F3
  reports the same four indicators unchanged on updates {0, 10, 20, 50, 100} and the collapse history over the later points. They are not an acceptance gate.

## 5. Budget (recomputed with the actual validation corpus; `gates/data-gates.json`, `budget`)
Conservative GPU job 1,881 s (setup 240 s + 3 x [410 s training at the measured RS01 0.41 s/update + 97 s evaluation at the measured *training* throughput, doubled + 40 s]) at
0.000747 USD/s + 2 CPU cores + 8 GiB, x 1.15 region multiplier. **Expected USD 1.65; worst case USD 2.54** (job timeout 2,700 s, two CPU checks of at most 600 s, storage reserve) against the **USD 3.00** limit.
`require_plan_approval` refuses a launch whose worst case exceeds the signed limit. Prices re-read on 2026-12-03 (A100-80GB 0.000747, CPU 0.0000131 per core-second, memory 0.00000222 per GiB-second).
Per-arm engine guards: 800 s and USD 0.75. Billing is cross-checked from the provider view committed after the run.

## 6. Scientific limitations recorded before the run
* A 6.66 M-token, 1,162-document, four-source English corpus (United States rights scope only); 1,000 updates is about 4.90 passes (32.66 M supervised positions of which
  6.66 M are unique and 26.0 M are repeated). Results describe memorisation-and-generalisation of this corpus, not a general language model.
* Three seeds, one architecture, no controls: no superiority, specialisation, reasoning or continual-learning claim; plastic-path magnitudes are reported, not interpreted.
* Domain = source (one to one): per-domain results are per-source results; held-out families exist but validation has 105 documents.
* Authorship: `not_synthetic` rests on a publication date <= 2022-11-30 and the owner's review, not proof. Admission rests on a **blanket owner approval**;
  **0 of 194 decision records carry an item-level checklist attestation** (all say `checklist_attestation:not_supplied`).
* Narrative essays are 36.7 % of train bytes (G0 passes) but 40.5 % of train tokens (above the 40 % convention by tokens; reported, not a gate).
* External benchmark contamination: `not_run`. Internal 13-gram leakage was measured at admission.
* The quadratic duplicate audit is not repeated in the job (section 3.5). Checkpoints live on the Modal volume `nz-checkpoints` (`rina-f3a-20261210/`), not in Git.
