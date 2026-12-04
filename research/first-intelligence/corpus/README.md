# Corpus v2 reconciliation (promoted release → canonical pipeline)

Status 2026-12-04: **technically reconciled, UNSIGNED. Nothing is admitted or frozen; approved growth since v1 is still 0.**
Input: `ferxalb/nightfall-zero-corpus@c97e4f47…`, `releases/2026-12-04-promoted-49577067/` (parquet sha256 `49577067…`), against
v1 snapshot `1c148df3…` (load_snapshot-verified) and tokenizer `tokenizer-bpe8192` (model sha256 `29302e67…`).
Reproduce: `python scripts/fi_corpus_reconcile.py fetch && python scripts/fi_corpus_reconcile.py reconcile` (≈ 6 min, 4 CPU).

Files (metadata only, no corpus text): `reconciliation-report.json` (all counts and checks), `inventory.jsonl` (per document:
schema-v2 record, URL, revision, raw/extracted/curated digests, license, attribution, pool, status, reasons, split),
`admission/<source>.rule.UNSIGNED.json` + `.evidence-manifest.jsonl`, `review/<source>/decisions.UNSIGNED.jsonl`
(`ReviewDecision` shape, every field empty), `consolidated-approval.UNSIGNED.json` (2,254 ids, digests, list sha256 `92371bcb…`).

## Manifest contradiction, resolved
- **1,162 admitted** = the v1 snapshot exactly. **1,498 pending** = `candidates/review-*.jsonl`.
- **2,483 promoted** = 1,658 from the owner-approved expansion parquet (`nightfall-zero-f3b-quarantine@9d16a910…`, sha256 `b2157679…`,
  statement "Súbelo todo a HF ya revisé el corpus lo apruebo", `technical_admission: pending`) + 825 legacy pending candidates
  (GovInfo 793, PMC 13, ebooks 18, devguide 1). 127 pending ids were promoted in their expansion version. 546 pending rows were not
  promoted (PMC 545, GovInfo 1) and stay pending. None of the 2,483 is in v1. Neither statement is a `ReviewDecision` or signed rule.

## Result (measured)
| | eligible | quarantined |
|---|---:|---:|
| programming | 1,430 | 0 |
| legal | 793 | 0 |
| natural sciences | 13 | 200 |
| narrative and essays | 18 | 29 |
| **total** | **2,254** | **229** |

Quarantine reasons: OpenStax (200: `unregistered_source` + `no_admission_rule_spec`; RFC-001 left its CC terms unresolved);
Standard Ebooks expansion editions (29: `required_rights_marker_missing`, they lack the ADR-0007 markers "US term basis: first
publication", `colophon_original_publication_year:`, `pre_genai_basis:`).
Passed for all 2,254: `admission_violations` (only the six signature-stage entries remain), the signed-rule preconditions, URL,
pinned revision (git blob SHA-1 equal to the committed frame), raw/extracted/curated digests (GovInfo curation reproduced from the
archived extracted text), quality, PII and third-party-rights screens. Duplicates against v1 (all splits) and within the batch:
0 exact, 0 normalised, 0 near (J ≥ 0.8). Scalable audit on predicted v2 (3,416 docs): `ok`, 0 cross-split pairs. v1 splits and
families unchanged; 74 batch documents joined v1 families and took their split; 27 leakage links resolved all material 13-gram
overlap involving the batch (one v1-internal case predates this batch). One oversize LSH bucket in the J ≥ 0.25 family index is
counted, not dropped.
Synthetic exclusion: 0 of 21 curriculum objectives occur in any text; all 21 curriculum documents were re-derived from their
original bytes at the pinned commit (blob SHA-1 and extracted text identical). Objectives are kept only as sha256 metadata and are in
no split. Generated-text and project-authorship screens: 0 hits.

Splits (eligible): train 1,997 / validation 172 / test 85. Decisions to make individually: 475 (per-source review samples + 63
quality-flagged documents).

## Train tokens (frozen v1 tokenizer, measured)
v1 train reproduced exactly: 6,660,568. Eligible batch: **train 8,308,248** (programming 4,671,150; narrative 2,169,132; legal
1,387,382; natural sciences 80,584), validation 582,997, test 1,006,810.
- **F5** (non-v1 only, CORPUS-REQUEST): train 8,308,248 (6,920,866 without new legal), held-out = batch validation/test; v1
  validation read-only for old-family evaluation.
- **Genesis Alpha** (v1 + v2, v1 held-out preserved): train 14,968,816.
The data policy keeps new legal material outside the current training allocation (2% target): the owner decides whether the 793
GovInfo documents are admitted now and how training excludes them.

## What the owner runs
1. Review the 475 must-decide documents (`must_decide_individually` in the approval draft) and the per-source rule drafts.
2. Sign once (records decisions, fills `decision_log_sha256`/`not_synthetic_basis`/`signer`/`signed_on`, signs the list):
   `python scripts/fi_corpus_reconcile.py record-approval --signer "<name>" --statement "<your words>" --not-synthetic-basis "<basis>" [--checklist-attested] [--reject "<doc_id>=[rights] <reason>"]`
3. Freeze (applies the signed rules with `apply_hetero_rule`, curates, freezes v1 + batch, verifies):
   `python scripts/fi_corpus_reconcile.py freeze` → then `python -m rina.data.cli verify-snapshot data/f3/snapshots/<id>`.
   Predicted id if all 2,254 are approved: `71a01c6cc01ffc769ac6171e8ec96c01c6594fe25e016874a7df3e6cf43793db`
   (`freeze --dry-run`). `scripts/f3_freeze.py` cannot freeze this batch: it is bound to `research/f3/corpus-20261203`.
4. Publish: make the dataset private, then `python scripts/f3_hf.py build data/f3/snapshots/<id>`,
   `python scripts/f3_hf.py push --message "v2: +N docs, snapshot <id>"`, tag `v1` (snapshot `1c148df3…`) and `v2` on the HF repo,
   update `release-manifest.json`, record HF commit, snapshot id and tokenizer hash.

## Still blocked
- Owner signature (steps 1–2). Nothing above was signed or decided by an agent.
- **The HF dataset reports `private: false`** (API, 2026-12-04). `f3_hf.py push` refuses a non-private repo; CLAUDE.md forbids public.
- `main` moved after `c97e4f47` (`da248d13` "training extension with 14,851,732 targets", `04c74d3b`); not reconciled here.
- GovInfo now totals 1,242 documents for a source registered as "≤ 450 documents" (F3-B ran `--total 1000`); owner to confirm scope.
- OpenStax and the 29 ebook editions need registration/rights evidence before any new review.
