# F5 — corpus coordination request (data gate D1)

Date 2026-12-04. From F5 (architecture research) to the corpus owner. Nothing here admits, freezes or publishes data. F5 only
states what it needs and what it observed.

## What F5 needs

**A frozen corpus release after v1, through the repo pipeline.**
- Human `ReviewDecision` records exist for every admitted document.
- `admission_violations` is empty.
- `rina.data.snapshots` writes the frozen snapshot, and `python -m rina.data.cli verify-snapshot <dir>` passes.
- The release is published to `ferxalb/nightfall-zero-corpus` as a versioned release with a tag (`v2`), together with its snapshot
  id, tokenizer hash and HF commit.

**F5's use of that release (amendment 1 §A5).**
- **Training set:** only the documents of that release that are NOT v1 / F3-A documents. No F3-A document is trained on again.
- **Validation and test:** that release's held-out splits, also excluding v1.
- **Old-family evaluation:** v1 validation, read-only.

**Size.** The budget assumes about 10M train tokens, with 20M as the sensitivity case. More is fine: every arm stays within one
pass under the equal-compute protocol.

## What was observed on the canonical dataset (read-only, metadata files only; no corpus text was downloaded)

Repository `ferxalb/nightfall-zero-corpus`, `main` = `c97e4f47de8cf87f57230045d98dcb9d2551fb2d` (2026-12-04T15:48Z):
"Promote 2,483 deduplicated Nightfall corpus documents".

**The promoted release** is `releases/2026-12-04-promoted-49577067/`, containing `audit.json`, `candidate-plan.tsv` and
`documents.parquet` (24.5 MB, sha256 `49577067…`). Its `audit.json` records:
- **Counts:** 2,483 promoted, 10,279,734 words, baseline 1,162 documents, no baseline duplicates.
- **By domain:** programming 1,430, legal 793, natural sciences 213, narrative and essays 47.
- **Owner approval:** `ferxalb/nightfall-zero-f3b-quarantine@9d16a910…`.

**The root `release-manifest.json` was not updated by that commit.** It still reports 1,162 admitted and 1,498 pending review.

**The repo has no tags.** `/refs` lists none; `research/f3/DATASET-HF.md` says to tag `v1` = snapshot `1c148df3…`.

**Locally,** `python -m rina.data.cli status` reports no frozen snapshot in this checkout, because the corpus directories are
gitignored and not restored here. The repo evidence still names v1 (`1c148df3…`) as the only frozen snapshot.

## Why F5 cannot use the promoted release yet

1. **It is not a frozen snapshot that `load_snapshot` verifies.** There is no snapshot id, no repo freeze report and no
   tokenizer hash for it. The CLAUDE.md rule is that training reads only `load_snapshot`.
2. **The approval is a reference to another repository.** It points to the quarantine repo's commit; the repo-side `ReviewDecision`
   records and `admission_violations` result for these 2,483 documents are not in this repository's evidence.
3. **It has 21 "curriculum records".** `candidate-plan.tsv` pairs source files with an authored "objective" sentence (for example,
   "Fix a borrowing error while preserving the caller's ownership."). If those objective texts, or any generated task text, enter
   a training split, that is synthetic training data and is forbidden. F5 asks that the release state explicitly that only the
   original source documents are in the train split, and that curriculum objectives are metadata excluded from the text.
4. **Manifests disagree.** The root manifest (1,162 admitted, 1,498 pending) contradicts the promoted audit (2,483 promoted). The
   release needs one consistent manifest before it can be bound into an authorization.

## Requested from the corpus owner (no action is taken by F5)

- Freeze the promoted documents that pass `admission_violations` into a new snapshot through the repo pipeline, and record the
  decisions and freeze report under `research/f3/corpus-<date>/`.
- Publish the release as `v2`, tag `v1` retroactively, and update the root `release-manifest.json`.
- Confirm the treatment of the curriculum records (item 3 above).
- Report the post-deduplication train-token count with the frozen tokenizer. F5 re-costs phase A from it and from A0.

Until then **F5 phase A is blocked by D1**, and the approved corpus growth since v1 counts as **0**. Only A0, which uses no data,
can run.
