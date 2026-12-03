# F3 — Corpus scaling (status of 2026-12-03, admission readiness added)

Private dataset copy, growth and maintenance: [`DATASET-HF.md`](DATASET-HF.md). Admission readiness (this update): heterogeneous family rule (`rina.data.provenance.hetero_rule`), `narrative_essays` domain, held-out leakage analysis, one consolidated review interface, four UNSIGNED rule drafts, deterministic curation, private archive. What the owner does next: [`ADMISSION-SIGNING.md`](ADMISSION-SIGNING.md). Archive/recovery: [`ARCHIVE.md`](ARCHIVE.md).

F1 is canonical, OPT-05 is closed, RS01 is **not supported**, no RS02. This directory holds the F3 corpus pipeline evidence and the F3-A pre-registration draft.
**Update (owner approval, 2026-12-03):** the owner stated in conversation that they reviewed the corpus, that the model is for the United States only, and that they sign and approve all of it. Recorded verbatim, with item-level checklist attestation marked *not supplied* (no interface export), in `corpus-20261203/review/*/decisions.jsonl` and `corpus-20261203/admission/signed/*.rule.json`; 1,162 documents were admitted by the four signed rules and frozen in one snapshot (`freeze-report.json`; snapshot data is local/gitignored). The table below is the state before that approval.

**Approved corpus size before approval: 0.**

| state | documents | what it means |
|---|---|---|
| acquired (quarantined) | 1,240 | fetched through a registered, robots-reviewed, rate-limited endpoint; raw bytes SHA-256 archived write-once |
| review-eligible | 1,162 | no automatic problem (license/provenance/date checks, quality, PII, rights markers, duplicates); a human may now look |
| human-reviewed | 0 | no `ReviewDecision` exists; no reviewer name or signature has been written by anyone |
| admitted | 0 | needs passing review gate **and** a human-signed family rule (ADR-0006) |
| frozen | 0 | needs admitted records and `freeze_snapshot` |

Full numbers (generated from the data, not typed): [`corpus-20261203/SUMMARY.md`](corpus-20261203/SUMMARY.md) and `corpus-20261203/stats.json`.
Per-document metadata (no text): `candidates-processed.jsonl`, schema-v2 `records.jsonl`; acquisition logs with the SHA-256 of every fetched file: `acquisition-logs/`.
Hashes of these evidence files: `corpus-20261203/SHA256SUMS`.

## Milestones (experimental targets, not compute-optimal quantities)
F3-A ≈ 4 M unique supervised training positions (in scope now) · F3-B ≈ 40 M · F3-C ≈ 111.5 M (not started). Duplicated exposure never counts as unique tokens.
Token numbers in this directory are **estimates**: UTF-8 bytes ÷ 5.62 (bytes/token implied by the F2 legal bigram evaluation) to ÷ 3.5 (assumed). No tokenizer has been fitted on quarantined text; the real count exists only after a frozen train split and the tokenizer fit.

## What the pipeline does (code: `src/rina/data/scale/`, CLIs: `scripts/f3_*.py`)
`f3_corpus.py acquire {pmc,pydocs,se,gov}` — resumable (archived URLs are never re-requested), immutable raw store, one request per source-interval (≥ 1 s PMC/GitHub/Standard Ebooks, 2 s GovInfo), robots enforced per request (fail-closed), eligibility decided **before** downloading article text where possible (PMC license/date/retraction from JSON; Standard Ebooks date/language/US-term from OPF + colophon).
`f3_process.py` — streaming quality, PII and rights-marker checks, exact/normalised duplicates, MinHash+LSH near duplicates verified by exact Jaccard, family grouping, source- and family-aware provisional splits, disk-backed 13-gram train↔held-out overlap, recall measurement against the exact reference.
`f3_review.py packet|record|status` — stratified, deterministic review packets (ADR-0006 default N=50 per family; all 27 Standard Ebooks works), importer for a **human-exported** decision file (all-or-nothing; reviewer must match; approve needs every checklist item ticked; reject needs class + note), gate via the existing `sample_gate`.
`f3_summary.py` — renders `SUMMARY.md`. Baselines (unigram/bigram/trigram) and the packing/tokenizer path exist as code (`rina.training.f3_baselines`, F2 learning modules) and run only after a freeze.

## Review packets (to be completed by a human; nothing recorded)
| source | documents in packet | packet id (prefix) |
|---|---|---|
| pmc-oa-cloud | 50 | 731a39458bdf |
| cpython-docs-v3-10-0 | 50 | 9b432c7ce1be |
| standard-ebooks-github | 27 | b3e6c65a8aa3 |
| govinfo-bills-118-scale | 50 | f92d7db5045c |

`data/f3/review/<source>/packet.html` is generated locally (it embeds quarantined text, so it is gitignored); `corpus-20261203/review/<source>/sample.jsonl` lists the sampled ids and `decision: null`. Open the HTML offline, decide each document, export, then `python scripts/f3_review.py record --source <id> --reviewer "<your name>" <export.json>`.

## Remaining admission blockers (all open)
1. **Human review**: 177 sampled documents, zero decisions. Gate per source: every sampled document decided, zero rights/authorship rejections.
2. **No signed rules.** The ADR-0007 heterogeneous rule is implemented and tested (per-document author, license, attribution and evidence preserved; bound to the decision log, the evidence manifest and the sample); four unsigned drafts are in `corpus-20261203/admission/`. A human must fill `decision_log_sha256`, `not_synthetic_basis`, `signer`, `signed_on`.
3. **Owner decisions** (ADR-0007): decided 2026-12-03 — `narrative_essays` domain, heterogeneous rules, supported license ids, translations/post-1930 stay excluded, SentencePiece 0.2.1 / vocab 8192. Still open: reviewer capacity and who signs.
4. **Authorship basis**: a publication/modification date on or before 2022-11-30 is a convention, not proof of human authorship. `synthetic_status` is `unknown` for every record; only a signer's stated basis can change it.
5. **Rights scope**: Standard Ebooks evidence is United States public-domain only (first publication ≤ 1930); non-US status is not established. PMC third-party material is excluded only by marker heuristics and by dropping figures/tables; the human checklist must confirm. CPython docs may contain separately licensed examples. Project Gutenberg remained unreachable (HTTP 503) and is still blocked; Wikipedia remains deferred.
6. **Composition**: eligible text is 37.8 % narrative/essays (over the 30 % target, under the 40 % cap), 27.0 % scientific (under 35 %), 19.8 % technical, 15.4 % legal. Rebalancing must be done by explicit selection at admission (never by relaxing a check); more PMC articles can be acquired with the same frame.
7. **Contamination**: external benchmark contamination is `not_run` (no reference sets exist). Internal train↔held-out 13-gram leakage was analysed (boilerplate vs document-specific): 12 held-out documents were material before family isolation; 20 family links were added in 3 rounds; 0 material remain (SUMMARY.md).
8. **Reference loader** limits freezing/packing to 5,000 documents and runs a quadratic exact duplicate audit (≈ 1.2 k documents here: feasible on CPU in CI but not measured yet). F3-B needs the scalable audit validated first.
9. **Persistence**: preserved in a private claude.ai artifact (no cost, owner-only); see `ARCHIVE.md`. Not in Git.
10. **Tokenizer, baselines, F1/control init gates on the new distribution** are post-freeze steps (protocol gates G2–G5).

## F3-A training protocol
[`f3a-protocol.md`](f3a-protocol.md) — pre-registration draft, **not launched, not authorized**: F1 variant E, FP32, TF32 off, B64/T512/chunk64/accumulation 1, 3 paired seeds, 1000 updates, corrected controls, statistical baselines, per-domain held-out loss, exposure/compute accounting, ESA-100 history reported but not required. Cost ceilings derived from measured RS01 rates: F1×3 ≈ USD 1.45, dense×3 ≈ 3.00, GRU×3 ≈ 5.90 (full matrix ≈ 10.35 ceiling; ≈ 7.45 expected) — these exceed the remaining F2 exposure and need a new owner authorization; no paid job was started.
