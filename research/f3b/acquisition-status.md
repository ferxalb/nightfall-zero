# F3-B corpus acquisition: actual progress and remaining admission requirements (2026-12-03/04)

Everything below is **quarantined**: not reviewed, not signed, not frozen, not trainable. Admitted F3-B corpus size today: **0 new documents** (F3-A: 1,162 admitted documents, 6,659,600 unique supervised training positions). Numbers come from `novelty-v2.json` and `tokenizer-eval-v2.json` (regenerate with `scripts/f3b_novelty.py`, `scripts/f3b_tokenizer_eval.py`); the first-session files `novelty.json` / `tokenizer-eval.json` are preserved unchanged.

## What ran this session (existing adapters, rate limits and robots rules unchanged)
Resumed from the verified private quarantine archive (`ferxalb/nightfall-zero-f3b-quarantine`, 3 archives, SHA-256 checked against its `MANIFEST.json`), restored the F3-A corpus copy (`f3_hf.py pull`) and the frozen snapshot/tokenizer from the private artifact archive (tar and tokenizer SHA-256 verified: `29302e67…`). New: `--skip-known` (unit ids of the F3-A evidence are treated as already inspected, so nothing admitted is re-requested) and two registered sources. Raw stores of all five sources re-verified: 0 problems. The private quarantine dataset was updated (five archives, hashes in its `MANIFEST.json`; HF git history keeps the earlier version).

| source | new requests/units this session | note |
|---|---|---|
| pmc-oa-cloud | windows 278–477 (F3-A used 0–169, quarantine had 60–277) | 395 articles acquired, 703 pre-fetch rejected (non-CC-BY licence, post-cutoff, manuscripts, …) |
| govinfo-bills-118-scale | `--total 1000`, F3-A ids skipped | 292 bills acquired |
| python-peps-02d07ca (NEW) | 599 files | 599/599 hashed equal to the pinned git tree; 0 failures |
| python-devguide-7dcba58 (NEW) | 53 files | 53/53 equal to the pinned tree; LICENSE verified CC0 1.0 |
| standard-ebooks-github | stopped by me at 33 works acquired | yield ≈ 10 % of inspected works (most sitemap slugs have no public repository at the expected URL, or fail the ≤ 1930 / non-translation checks); stopped to stay under the 40 % narrative cap; resumable |

## Corpus totals now (all quarantine)
2,482 acquired documents, 60.9 MB, **14,969,220 tokens** with the unchanged BPE-8192 tokenizer (0 unknown tokens, 0 round-trip failures, coverage 1.0). Bytes/token vs the F3-A train split of the same domain: legal 0.995, narrative 0.980, natural sciences 0.974, **programming 0.940** (PEP text is ≈ 6 % less compressible; the vocabulary does not break, a refit is a separate lineage decision).

Genuinely new content (scalable audit against all 1,162 admitted documents of every split and against each other, Jaccard ≥ 0.8 or exact normalised match): **417 duplicates flagged, 2,065 new documents** (the PMC/GovInfo duplicates are re-acquisitions from the first F3-B session, caught by the audit; PEPs 2, Standard Ebooks 10).

| domain | new unique supervised positions (before review) | new and no automatic problem |
|---|---|---|
| legal | 1,972,987 | 1,680,481 |
| narrative_essays | 3,439,614 | 3,119,031 |
| natural_sciences | 3,982,634 | 3,828,656 |
| programming | 2,711,755 | **537,557** |
| **total** | **12,106,990** | **9,165,725** |

"No automatic problem" = candidate-level checks (licence evidence, PII, third-party-rights markers, authorship, date) plus the unchanged quality gate; it is **not** review eligibility from `f3_process.py` (family grouping, near-duplicate groups, leakage isolation and splits were not re-run for F3-B: `f3_process.py` writes into the hash-pinned F3-A evidence directory and must first be given an F3-B output directory and the admitted set).

## Progress toward the 15 M milestone
Target: 15,000,000 unique admitted supervised **training** positions. Admitted now: 6,659,600 (all F3-A). Need +8,340,400.
* Upper bound if every non-duplicate candidate passed review and went to train: 6.66 M + 12.11 M = 18.77 M.
* Using candidates with no automatic problem and F3-A's observed train share of positions (82.3 %; **an estimate**, new splits are not assigned): 6.66 M + 9.17 M × 0.823 ≈ **14.2 M**, i.e. ≈ 0.8 M short before any human-review attrition.
* **1,680,334 further positions (422 PEPs, upper bound before near-duplicate groups) are blocked only by licence id**: those PEPs say "placed in the public domain" without the CC0 alternative, and `public domain dedication` is not in `SUPPORTED_LICENSES`. With an owner decision for that id the same estimate becomes ≈ 15.6 M. The 106 PEPs that state CC0-1.0-Universal and the devguide (CC0) are already admissible by licence.
* Domain shares of train positions if all of that estimated text were admitted (F3-A train: legal 0.82 M, narrative 2.70 M, science 1.78 M, programming ≈ 1.36 M): legal ≈ 15 %, natural sciences ≈ 35 %, narrative ≈ 37 % (under the 40 % cap), programming ≈ 13 % (design share 20 %): **programming is the under-represented domain**, because the only historical programming sources with licence ids already supported (PSF-2.0, CC0, 0BSD) are CPython docs (done in F3-A), PEPs and the devguide.

## Further programming sources investigated (rights read at pinned pre-cutoff commits; NOT registered, nothing acquired)
Each repository's LICENSE was read at the commit shown; file counts are from `git ls-tree`. All are permissive, but none of **MIT, BSD-3-Clause, Apache-2.0, PostgreSQL** is in `SUPPORTED_LICENSES`; adding an id is an owner/ADR decision, after which the same pinned-frame adapter (`pyrepos.py`) can register them with a committed tree listing.
| repository | commit (≤ 2022-11-30) | licence text seen | files |
|---|---|---|---|
| rust-lang/book | 72b2348d78082d6a09a666a64578655efbdc17c3 | MIT (LICENSE-MIT; dual MIT/Apache per repo) | 105 md |
| rust-lang/reference | b17be545ef74614a408b1fe3ebc6aa8fa4c1e9bf | MIT | 113 md |
| django/django (docs/) | 0db8bf3d60f7a027391ce89555bdb4a95ad0a227 | BSD-3-Clause | 550 txt |
| postgres/postgres (doc/src/sgml) | d74a366aa2fa3f11fc4fbd1b2817ac252f6f9ba4 | PostgreSQL licence (COPYRIGHT) | 385 sgml (SGML needs an extractor) |
| numpy/numpy (doc/source) | 557a752db3aa7cd4f34746a53ee011a33b6a86bc | BSD-3-Clause | 290 rst |
Not usable: Project Gutenberg (HTTP 503 "maintenance" again today), Wikipedia/Wikisource and MDN (share-alike), Linux/Git documentation (GPL-2.0, not a supported id).

## Remaining admission requirements (unchanged gates, none satisfied for F3-B documents)
1. `f3_process.py` for F3-B into a **new** output directory (not `research/f3/corpus-20261203/`), with the admitted F3-A set as a fixed reference: families, near-duplicate groups, leakage isolation, split assignment (documents in F3-A validation/test never move; new families by the existing source- and family-aware rule), plus held-out validation families from the new corpus.
2. Human review packets and `ReviewDecision`s per source (sampling gate with zero rights/authorship rejections; Standard Ebooks all works individually; PEPs: the checklist must confirm third-party material and the emails already stripped from headers).
3. Owner decisions: licence id for public-domain-dedicated PEPs (+ any of the licences above); narrative/legal/science composition (explicit selection, never relaxed checks); reviewer capacity and signer.
4. Newly signed heterogeneous rules per source (`f3_admit.py draft`; the PEP/devguide sources have no draft entry yet in `rina.data.scale.admission.SOURCES`), `decision_log_sha256`, `not_synthetic_basis`, `signer`, `signed_on` filled by a human.
5. `f3_freeze.py` + `verified_rows_scalable` audit on the new snapshot, tokenizer measurement on the frozen train split (identity unchanged), `f3_hf.py build/push` as a v2 tag.
6. Scope stays **United States only**; PD status of Standard Ebooks is first publication ≤ 1930; PMC third-party material excluded by heuristics and the checklist; authorship `synthetic_status` stays `unknown` until a signer states a basis; external benchmark contamination stays `not_run`.

## Update 2026-12-05: licence decision, prepared sources, coordination
* **Licence policy authorized** (owner, 2026-12-04): `NZ-PEP-PUBLIC-DOMAIN-DEDICATION` (distinct from CC0), `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `Apache-2.0`, `PostgreSQL` added to `SUPPORTED_LICENSES` (the permissive ones require licence-text hash and copyright notice per document). Implementation and candidate registration only: not admission, not a signed review. This unlocks the 422 public-domain-dedicated PEPs (1,680,334 positions, an upper bound before near-duplicate groups): the estimate above becomes ≈ 15.6 M if all pass review.
* **Five further programming sources registered** with verified pinned revisions and licence evidence, not acquired (see `integration.md`). The estimate does not include them (no counts exist).
* **Coordination:** a separate Corpus Intelligence agent owns large-scale acquisition and HF corpus persistence; this work does not duplicate its acquisitions and no longer writes shared manifests (see `integration.md`, which also discloses the earlier in-place update of the quarantine dataset's root manifest).
* Admitted F3-B corpus size remains **0**. `scripts/f3b_process.py` writes F3-B processing evidence to a new directory; the fixed-reference rule for F3-A documents is now implemented there (`apply_fixed_reference`, tested; run needs `python scripts/f3_hf.py pull` first) and output goes to content-addressed `research/f3b/processing-<sha16>/`.
