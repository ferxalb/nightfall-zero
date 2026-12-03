# F3 admission: what the owner does (review, sign, authorize)

Status 2026-12-03: **0 reviewed, 0 admitted, 0 frozen. Approved corpus size 0.** Four rule drafts exist, all unsigned. Nothing below was done on anyone's behalf.

## 1. Review (one file)
1. Open `data/f3/review/f3-review.html` offline (it embeds quarantined text, so it is gitignored; a private copy is in the archive artifact, see `ARCHIVE.md`). Four sections (PMC 50, CPython 50, Standard Ebooks 27, GovInfo 50 = 177 documents). Each document shows its own author(s), license, publication date, attribution, source URL, raw and text SHA-256, family, provisional split, 13-gram overlap, the recorded rights and authorship evidence, automatic problems, quality flags, an excerpt, and the source-specific checklist. Approve unlocks only when every item is ticked; reject needs a class and a note.
2. Enter your name, **Export decisions (one file)**, then `python scripts/f3_review.py record-all --reviewer "<your name>" f3-review-decisions.json`. The import is all-or-nothing across the four sources and appends to `corpus-20261203/review/<source>/decisions.jsonl`.
3. `python scripts/f3_review.py status` shows the gate per source (every sampled document decided, zero rights/authorship rejections).

## 2. Sign rules (per source)
Drafts: `corpus-20261203/admission/<source>.rule.UNSIGNED.json`, bound to `<source>.evidence-manifest.jsonl` (per-document digest of author, license, evidence, hashes, family and split) and to the sample. Human-only fields are the literal `PENDING_OWNER`:
`decision_log_sha256` (`python scripts/f3_admit.py hash-log <source>`), `not_synthetic_basis` (your stated basis), `signer`, `signed_on`.
Place the completed file as `corpus-20261203/admission/signed/<source>.rule.json` and copy its manifest next to it. `python scripts/f3_admit.py verify` then applies every signed rule and prints approved/excluded counts. A document passes only if its own license is in the rule's allowed list, it has an author, an attribution string, rights and authorship evidence and every required marker, it was not rejected, its metadata matches the signed manifest, it has no unreviewed quality flag and no near-duplicate.
Supported license ids: CC-BY-2.0/2.5/3.0/4.0, CC0-1.0, PSF-2.0, 0BSD, US-GOV-17-USC-105, US-PD-pre-1931-publication (US term only; non-US status is not established). Translations and works first published after 1930 stay excluded.

## 3. After signing (not started)
`curate_records` (deterministic removal of verified wrapper text, GovInfo only) → `freeze_snapshot` → tokenizer fit on train (vocab 8192, SentencePiece 0.2.1) → baselines → packing → F3-A authorization with a numeric cap (`f3a-protocol.md`).
