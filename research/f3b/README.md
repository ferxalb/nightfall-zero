# F3-B / Genesis capability evaluation — status of 2026-12-03

**Update 2026-12-04 (F3-B1 preparation, evaluation complete at commit 82d9967, results preserved unchanged):** corpus acquisition resumed from the verified quarantine archive (2,482 quarantined documents, 12.1 M new unique positions before review, 9.2 M with no automatic problem; admitted F3-B size still 0): [`acquisition-status.md`](acquisition-status.md). Pre-registered, unsigned, unlaunched: continued-pretraining protocol [`continuation-protocol.md`](continuation-protocol.md) and nucleus-sampling diagnostic [`sampling-protocol.md`](sampling-protocol.md). Two programming sources registered (pinned PEPs and Developer's Guide; frames in `frames/`). No paid job was run.

Preserved F3-A results (unchanged, not reopened): L0 PASS 3/3 · L1 PASS 3/3 · L2 bigram supported · L2 trigram not supported · ESA-100 failed in all seeds · L5 deferred. F1, OPT-05, RS01 are closed; no router change, no architecture change, no RS02/OPT-06.

## 1. Capability evaluation (Phase 1): ready, NOT launched, NOT authorized
* Pre-registered protocol: [`eval-protocol.md`](eval-protocol.md) (six measurements, integrity gates, paired reporting, non-claims). Code: `src/rina/training/f3_eval.py`, `f3_eval_report.py`; jobs: `infra/modal/f3eval.py`, `f3eval_plan.py`.
* Validated without any paid resource: 8 unit tests of the module on a tiny CPU model (reset ≡ truncation, incremental decoding ≡ full forward, ablations on copies, routing counts, stage-failure isolation, paired report across 3 models), 7 plan/authorization tests, CI full suite **806 passed / 0 failed** (`ci-validate.log`), and one **CPU dry run of the whole protocol on the real validation pack and tokenizer with a randomly initialised model (not a checkpoint)**: all gates true, 40 of 1,283 rows, 24 s. The GPU path (`grouped`/`chunk_wy` CUDA kernels at the evaluation shapes) is untested here: CPU `grouped` matches the loop oracle at every shape (max |Δ| 1.2e-6), and each measurement stage fails independently so a CUDA problem cannot discard the rest.
* **Exact cost bound** (`infra/modal/f3eval_plan.py::budget_report`, rates of `infra/modal/plan.py`; A100-80GB 0.000747 USD/s × 1.15 broad-US-region multiplier; CPU 0.0000131 USD/core/s, memory 0.00000222 USD/GiB/s):

| job | what | estimate | timeout | expected USD | worst case USD |
|---|---|---|---|---|---|
| `hf_save` | CPU: hash-verify the three F3-A checkpoints and copy them to the private HF model repo `ferxalb/nightfall-zero-f3a-checkpoints` | 240 s | 600 s | 0.0084 | 0.0210 |
| `eval` | one A100-80GB, region `us`, no network, checkpoints/snapshot/tokenizer mounted read-only, results to a new volume | 480 s | 900 s | 0.4366 | 0.8186 |
| reserve | new result volume / transfer | — | — | 0.0100 | 0.0100 |
| **total** | | | | **0.658** | **1.052** (limit 1.50, headroom 0.448) |

  The 480 s estimate is conservative: the CPU dry run needed 24 s for 40 rows and the F3-A arms trained for 144–189 s each, so setup should dominate. It is an estimate, not a measurement; the signed limit is the worst case.
* **Authorization**: `eval-authorization.draft.json` is generated and UNSIGNED (`approver` empty, `signed_on` null; `make_eval_authorization.py --check` verifies it is current in CI). To launch the owner copies it to `research/f3b/eval-authorization.json` and fills `approver` and `signed_on`; then `modal run -m infra.modal.f3eval::save_hf --authorization …` and `::evaluate --authorization …`. Nothing paid was run.
* **Checkpoints on HF**: the private repo exists and a 12 MiB LFS upload/hash round-trip was verified from this session (probe removed); the three checkpoints live only in the Modal volume `nz-checkpoints`, which this session cannot read, so they are **not yet on HF** (`python scripts/f3_hf_ckpt.py verify` currently reports all three missing). The `save_hf` job is the only step that puts them there. Risk: if the Modal secret `huggingface-secret` is read-only the job stops at its first call (cost ≈ USD 0.01) and the owner supplies a write token.

## 2. F3-B corpus scaling (Phase 2)
### 2.1 Scalable snapshot audit — validated against the exact reference (`audit-validation.json`)
`rina.data.scale.audit` (NumPy MinHash signatures bit-identical to the reference `MinHasher`, LSH 32×4, exact-Jaccard verification, exact normalised-duplicate check) and `rina.data.learning.scalable.verified_rows_scalable` (same content-address/provenance checks as the reference loader, no 5,000-document bound, audit memoised outside the snapshot). On the F3-A snapshot (1,162 documents): exact quadratic reference 315 s vs scalable 17 s; pairs with Jaccard ≥ 0.5: 29 vs 29 found, 0 false pairs; ≥ 0.6: 11/11; ≥ 0.7: 1/1; **≥ 0.8: the corpus has none, so recall at the registered threshold is untestable on natural pairs**; on in-memory perturbed variants (2 % edits) 19/19 variants with exact Jaccard ≥ 0.8 were found (95 % lower bound ≈ 0.85 by the rule of three; theory: P(candidate | J = 0.8) ≈ 1 − 5e-8). Signatures equal the reference on 12 real documents and in unit tests including 2^61 boundary values. Extrapolated at 7,000 documents: ≈ 104 s scalable vs ≈ 3.2 h reference. Limits: the audit is not a proof of zero near-duplicates (LSH can miss pairs below ~0.6); NumPy is not in `uv.lock` (CI installs it separately; lock unchanged).

### 2.2 Tokenizer (`tokenizer-eval.json`): the frozen BPE-8192 can support the expanded corpus
Model SHA-256 `29302e67…` equals the F3-A signed binding; nothing was refitted, token identities are unchanged, so **checkpoint continuation remains possible**. On the quarantined candidates (see 2.3): 0 unknown tokens, 0 round-trip failures, character coverage 1.0, bytes/token versus the F3-A train split of the same domain: legal ≈ 1.00×, narrative ≈ 0.99×, natural sciences ≈ 0.97× (≈ 2.6 % more tokens per byte on new PMC text). This says the vocabulary does not break; it does not show that BPE fitted on 27 MB is optimal for 160 MB, and a refit remains a separate lineage decision.

### 2.3 Actual acquisition progress (all QUARANTINED: unreviewed, unadmitted, unfrozen)
Existing adapters, rate limits and robots rules unchanged. Numbers are from `novelty.json` / `tokenizer-eval.json` (regenerate with `scripts/f3b_novelty.py`, `scripts/f3b_tokenizer_eval.py`).

Session acquisition (≈ 40 min wall time, one request per source-interval): 1120 candidate documents, 22.6 MB, 5,277,985 tokens with the frozen tokenizer; raw stores verified (0 problems); private recoverable copy: dataset `ferxalb/nightfall-zero-f3b-quarantine` (3 archives, 13.2 MB, hashes in its `MANIFEST.json`).

| domain | candidates | UTF-8 MB | tokens | bytes/token |
|---|---|---|---|---|
| legal | 703 | 7.6 | 1,525,843 | 4.97 (F3-A 4.96) |
| narrative_essays | 10 | 4.1 | 1,106,663 | 3.67 (F3-A 3.71) |
| natural_sciences | 407 | 11.0 | 2,645,479 | 4.16 (F3-A 4.26) |

**Genuinely new content** (scalable audit of every candidate against the 1,162 admitted documents of all splits and against each other, Jaccard ≥ 0.8 or exact normalised match): **406 of 1120 candidates (36%) are duplicates of already-admitted F3-A documents** and 714 are new.

| source | candidates | duplicates of F3-A | new |
|---|---|---|---|
| govinfo-bills-118-scale | 703 | 190 | 513 |
| pmc-oa-cloud | 407 | 206 | 201 |
| standard-ebooks-github | 10 | 10 | 0 |

* Cause and correction: I started PMC at `--first-window 60`, but F3-A had listed 170,000 packages (windows 0–169), so 206 PMC articles (and 190 GovInfo bills, because the stratified frame overlaps F3-A's 450) were re-acquired. The audit caught it; PMC was resumed from window 170 (now the documented default offset in `DATASET-HF.md`). The Standard Ebooks run re-fetched 10 works, all already admitted, and 98 of 123 inspected sitemap slugs returned HTTP 404 at `src/epub` (checked with curl), so that adapter's yield is ≈ 8 % of inspected works.
* **Unique supervised positions toward the ≈ 40 M target** (positions = tokens − 1 per document, before PII/quality/rights review, before human review and before `f3_process.py` family/leakage isolation, so an upper bound on what can be admitted):
  F3-A admitted train **6,659,600** + new quarantined **2,494,188** (legal 1,127,339, natural sciences 1,366,849, narrative 0, programming 0) = **9,153,788 = 22.9% of the target at best; 30,846,212 remain.** Admitted F3-B corpus size today: **0 new documents** (nothing reviewed, signed or frozen).
* Throughput observed: ≈ 20 M characters/hour for PMC at the 1 s/request limit, i.e. ≈ 5 M tokens/hour, so the remaining ≈ 30.8 M positions is ≈ 6 h or more of rate-limited acquisition for PMC-type text alone (more for sources with lower yield). Rate limits were not relaxed and requests were not parallelised against one host.
* Composition: all new text is legal and natural sciences; narrative has no new text and programming has no adapter with capacity (see §3, step 2), so the 40 % per-domain cap and the 35/30/20/15 design shares cannot be met by acquisition with the current adapters; this is an owner decision, not something to fix by relaxing a check.

### 2.4 Rights and signatures
US-only scope is untouched. The four signed rules are bound by SHA-256 to their exact evidence manifests and decision logs and exclude every other document (`not_in_signed_manifest`); `tests/unit/test_f3b_signatures.py` proves a newly acquired document is excluded by a valid signed rule and that the committed signed manifests contain only F3-A documents. No review decision, rule or signature exists for any F3-B document.

## 3. Minimum path to F3-B training (no new roadmap; ordered, each step gated)
1. Owner signs `eval-authorization.json` (USD 1.50 cap) → `save_hf` (checkpoints off Modal) → `evaluate` → `paired-report` committed. Independent of the corpus; also fixes the continuation-vs-fresh decision with evidence.
2. Keep acquiring with the existing adapters (PMC from `--first-window 170`, GovInfo `--total`, Standard Ebooks) and **add a programming source**: the CPython-docs adapter is a single pinned tag (351 documents, ≈ 1.4 M tokens) and cannot approach its 20 % share of 40 M; this needs a new registered source (robots/rights review and owner registration), which this session did not do.
3. `scripts/f3_process.py` on the whole candidate set (dedup against the admitted set, families, leakage isolation) → review packets → human `ReviewDecision`s → newly signed rules → `f3_freeze.py` → `f3_hf.py build/push` (v2 tag). Splits stay stable; new families go to train, validation or test by the existing rule.
4. Re-run the audit through `verified_rows_scalable` on the new snapshot (cache outside the snapshot), re-run the tokenizer measurement on the frozen train split, then a pre-registered F3-B training protocol (the F3-A protocol with the new exposure accounting; continuation from the HF-saved checkpoint is allowed because the tokenizer is unchanged) and an owner cost cap.

Measured rates for the cap discussion (estimates until measured on F3-B): F3-A trained 1,000 updates of 32,768 positions per seed in 144–189 s. One pass over 40 M unique positions ≈ 1,221 updates ≈ 3–4 min of A100 time per seed (≈ USD 0.15–0.20 at 0.000859 USD/s including the region multiplier); the binding constraint on F3-B is acquisition and human review time, not compute.
