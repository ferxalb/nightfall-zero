# ADR-0007: F3 corpus scaling — sources, evidence, and what stays human

Status: **proposed by the F3 directive (2026-12-03); every item under "Owner decisions" is open.** This ADR amends nothing in ADR-0001/0006: acquisition never approves, only a human `ReviewDecision` plus a human-signed family rule plus a frozen snapshot can admit data, `admission_violations` is unchanged, and no rule has been signed.

## Milestones (experimental targets, not compute-optimal quantities)
F3-A ≈ 4 M unique supervised training positions (immediate scope); F3-B ≈ 40 M; F3-C ≈ 111.5 M. Duplicated exposure (epochs, repeated documents, near-duplicates) is never counted as unique tokens. Provisional composition 35 % scientific / 30 % narrative and essays / 20 % technical / 15 % legal. Quotas never justify admitting a questionable document; the 40 %-per-source and per-domain cap from the F2 READINESS packet stays.

## Registered sources (permit acquisition into quarantine only; `data/registry/sources.yaml`)
| source_id | what | official endpoint | rights basis recorded per document |
|---|---|---|---|
| `pmc-oa-cloud` | PMC OA articles | PMC Cloud Service bucket (named by PMC as an allowed automated service) | JSON `license_code` ∈ {CC BY, CC0} **and** the XML's own license statement agree; not retracted/OCR/manuscript; published ≤ 2022-11-30 |
| `cpython-docs-v3-10-0` | CPython `Doc/*.rst` at commit `b494f5935c92951e75597bfe1c8b1f3112fec270` (tag v3.10.0) | raw.githubusercontent.com, pinned commit | PSF-2.0 per `Doc/license.rst`/`LICENSE` at that commit (hashes recorded) |
| `standard-ebooks-github` | public-domain editions | project sitemap + raw.githubusercontent.com | US public domain by first-publication year ≤ 1930 parsed from the colophon; edition modified ≤ 2022-11-30; **no non-US claim**; translations excluded pending translator-rights review |
| `govinfo-bills-118-scale` | BILLS-118 introduced bills | www.govinfo.gov (ADR-0006 frame) | `US-GOV-17-USC-105`; third-party-rights and private-bill markers quarantine |

Not used: E-Utilities (its `robots.txt` is `Disallow: /`), Project Gutenberg (HTTP 503 on 2026-12-03; rights terms unread — **still blocked**), Wikipedia (deferral preserved), any PDF.

## Per-document evidence recorded for every candidate
canonical URL, source id, retrieval timestamp, raw SHA-256 of every fetched file, extracted-text SHA-256, extraction version, license id, `rights_evidence`, `authorship_evidence`, required attribution string, author(s), publication date, revision, language, acquisition method, and the complete list of automatic problems. Evidence strings are copied from the source, not paraphrased into approvals.

## Pre-generative-AI boundary
A document is a candidate only if its publication year (PMC), edition-modified date (Standard Ebooks) or pinned commit date (CPython) is on or before **2022-11-30**. This is a convention (public release of ChatGPT), not proof of human authorship; it only reduces the chance of machine-generated text. `synthetic_status` stays `unknown` for every record until a human asserts otherwise.

## Scalable processing (what changed and what did not)
Streaming, resumable, content-addressed acquisition (`CachedFetcher`, `CandidateLog`, `RawStore`); streaming quality/PII/exact/normalised/near-duplicate processing with documents read one at a time from disk; MinHash(128)+banded LSH(32×4) candidates verified by **exact** Jaccard on word 5-shingles, reusing the verified `MinHasher`; recall measured against the existing exact `brute_force_pairs` on a bounded sample (`stats.json`); disk-backed (sqlite) 13-gram leakage index; family grouping by union-find over verified near-duplicate pairs and per-work/per-article family keys; source-aware, family-aware provisional splits by character share. The 5,000-document reference loader and its quadratic audit are **unchanged** and still gate F3-A freezing; a scalable replacement needs separate validation before F3-B.
Pure-Python MinHash costs O(num_perm × shingles) per document (acceptable to ≈ 10⁸ words, slow beyond); a vectorised path needs a dependency decision (numpy is not in `uv.lock`).

## Owner decisions still open (none is assumed)
1. **Domain label** for narrative/essays: `english_foundations` is used provisionally; adding `narrative_essays` to `DEFAULT_DOMAINS` is a schema decision.
2. **License identifiers**: SPDX `CC-BY-x.y`, `CC0-1.0`, `PSF-2.0`; internal ids `US-PD-pre-1931-publication` and `US-GOV-17-USC-105` (not SPDX). Approve the allow-list passed to `admission_violations`.
3. **Family-rule extension**: the current `apply_rule` assigns one `author`/`license_id` per rule and GovInfo-specific evidence. Heterogeneous families (PMC, Standard Ebooks) need per-document author/license/attribution preserved from the candidate record. Proposed: a rule variant that *requires* each document's recorded license to be in the rule's allowed set and keeps per-document author and attribution; unsigned and unimplemented as an approval path.
4. **Translations** (translator rights) and **works first published 1931 or later** remain excluded unless an individual rights review is supplied.
5. **Persistence** of the raw store and extracted text: the container's disk is ephemeral. Options: Modal volume (paid storage, needs authorization) or CI artifacts. Until decided, only metadata, hashes and manifests are committed; text is reproducible from the pinned frames.
6. **Review capacity**: ≥ 4 packets of up to 50 documents (see `review/`), reviewer identity and the signed rule per source family.
7. **Tokenizer dependency**: `sentencepiece==0.2.1` stays an optional extra; fitting happens only after a frozen train split exists.

## Consequences
Eligible-for-review counts and token estimates in `stats.json` are *upper bounds on what could be admitted* and are estimates (no tokenizer has been fitted on quarantined data). Admitted corpus size remains **0**.

## Update 2026-12-03 (owner authorization, admission readiness)
Implemented as authorized: decision 1 (`narrative_essays` in `DEFAULT_DOMAINS`; Standard Ebooks use it), decision 2 (license ids above are `SUPPORTED_LICENSES`; 0BSD added for documentation code; the allow-list a rule signs must be a subset), decision 3 (`rina.data.provenance.hetero_rule`: per-document author/license/attribution/evidence preserved, rule bound to decision-log hash + per-document evidence manifest + review sample, unsigned drafts do not validate), decision 4 (translations and post-1930 works stay excluded; US public-domain status is recorded as US-only), decision 7 (SentencePiece 0.2.1, vocabulary 8192 unchanged). Decision 5 (persistence): private artifact, see `research/f3/ARCHIVE.md`. These are implementation and policy decisions, not document-level admission signatures; **no document is admitted and no rule is signed.**
Added: boilerplate-vs-specific held-out leakage analysis with family isolation of material leakage (`rina.data.scale.leakage`, thresholds are conventions: boilerplate = 13-gram in >= 5 documents; material = >= 5 % specific-shared); deterministic curation of admitted documents (`rina.data.scale.curate`; only verified GovInfo wrapper text, 449/449 match); the 5,000-document reference loader is unchanged.

## Update 2026-12-03 (owner approval and signature)
Owner statement (verbatim): "I accepted, I review all and this model is based on USA for USA, made in USA. Not in others country's . I sign and approve all corpus". Effect: (1) decisions "approve" recorded for the 177 sampled documents and for the 17 unsampled documents carrying heuristic quality flags (reviewer "Fernando Albornoz (owner, explicit conversation approval)"; evidence marks the checklist attestation as not supplied; decisions did not come from the interface export); (2) the four rules are signed with the same statement as the stated basis; (3) rights scope is **United States only**: US-public-domain, US-government, CC and PSF licenses are used within that scope and non-US rights are not established; (4) not-synthetic basis is the pre-2022-11-30 date convention plus the owner's review, not proof of human authorship. Consequence: 1,162 documents admitted and frozen. Any non-US use of the corpus or a model trained on it needs a separate rights review.

## Update 2026-12-03 (owner entity)
The owner states that the project owner is a United States startup, **Enosis Labs, Inc.**, and that the model is built in and for the USA. Recorded as the owner's statement; it is context for the United States rights scope above, not a legal opinion, and it does not widen the scope or alter any signed rule (the signed rule files and their hashes are unchanged).
