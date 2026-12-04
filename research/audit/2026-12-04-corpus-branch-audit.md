# Audit: `corpus/rina-language-acquisition-2026-12` (read-only, NOT merged)

Date: 2026-12-04. Branch head `f2ae5f9` (remote). Audited from `git` objects only; nothing checked out, merged or pushed to it.

## Findings

1. **The branch changes nothing.** Merge base with `main` is `3544f6d` (PR #7). The branch has 3 commits, and all touch one file,
   `research/corpus-development/2026-12-source-research.md`. `d541dcd` adds it (+175), `f8870ca` edits it (+19/-4) and
   `f2ae5f9` deletes it (-190, "remove superseded source investigation"). The branch tree `3eb6177d` is **identical** to
   the merge-base tree. A three-way merge (`git merge`, or a GitHub PR diff) therefore applies zero changes.
2. **The "mass deletions" (336 files, -90,890 lines) are an artifact of a two-dot diff against `main`.** The branch is
   40 commits behind `main`, so `git diff main <branch>` shows every file `main` added since `3544f6d` as deleted.
   These include all H1/H1b/H1c, F3-B/F3-B1 and F4 work, `tools/firecrawl-intake` (8 files), 15 new `src/rina` files and 22 tests.
   They also include **169 files under `research/f4`**: F4-01 results, integrity records and authorizations.
   `research/foundation/f1` is not affected (0 files). Nobody deleted these files on the branch. They would be lost only if
   someone replaced `main` with the branch (reset, force-push, or checkout-and-commit of its tree). That must not happen.
3. **`uv.lock` / `pyproject.toml` (-167 / -2 lines vs main): the same artifact.** The branch has the merge-base versions.
   `main` added them in `87831d5`: the optional extra `scale = ["numpy>=1.26,<3"]` and the matching lock entries `numpy` 2.4.6 and 2.5.5.
   The two versions are resolved per Python marker. These are needed by `rina.data.scale` and its tests in the pinned image.
   Taking the branch's lock would silently drop numpy from the pinned environment.
4. **Content of the added-then-removed document** (version `f8870ca`). It is a source and rights investigation (OANC,
   NARA interviews, NASA transcripts, Ubuntu IRC, Common Pile and others) with aggregate measurements copied from committed reports.
   A scan found no corpus text excerpts and no credentials or tokens (no `hf_…`, key or password patterns).
   No new data was acquired. The document states that no rows were fabricated. Its sources are all unregistered, so
   under `CLAUDE.md` none can be admitted without registration, rights resolution and human review.

## Recommendation

- Do not merge. A merge would add nothing but a merge commit.
- If the owner wants the investigation kept, recover it from `f8870ca` as a new `docs(corpus)` commit on top of current `main`.
  The branch's own last commit calls it "superseded", but it does not name the replacement. The owner should confirm which version is meant.
- Never resolve this branch by taking its tree or its `uv.lock`. Doing so would delete the F4 evidence and the numpy pin listed above.
- Deleting the branch is safe for code and evidence, since its net content is empty. The investigation would then survive only in unreachable history, so keep the branch until the owner decides.
