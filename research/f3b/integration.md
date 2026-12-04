# F3-B integration with the Corpus Intelligence agent (2026-12-05)

Roles. The Corpus Intelligence agent owns large-scale acquisition, conversational data, source research and the HF corpus persistence. This repository's F3-B1 work owns: licence-policy code, source registration evidence, the continuation experiment and its cost plan. **No acquisition of the five sources below has been run here** (nothing to duplicate); no shared quarantine manifest is written by this work from now on.

## Rules for every exchanged artifact
* Immutable and content-addressed: `scripts/f3b_manifest.py build` writes `<name>-<sha256[:16]>.manifest.json` to a NEW path (identical content → identical path; different content never overwrites). Updates are new manifests naming their predecessor (`supersedes`). `verify` re-hashes every listed file.
* Neither side edits the other's manifests, the HF quarantine `MANIFEST.json`, nor `data/registry/sources.yaml` entries it does not own. Integration = reading verified manifests, not merging working copies.
* Acquisition never approves; admission needs a human `ReviewDecision` + frozen snapshot (unchanged). Pools handed to training are only snapshots read through `load_snapshot`.

## Licence policy (owner-authorized 2026-12-04; code in `rina.data.provenance.hetero_rule`)
New supported ids: `NZ-PEP-PUBLIC-DOMAIN-DEDICATION` (distinct internal id: a pinned PEP states, verbatim, that it is placed in the public domain; **not** CC0 unless the pinned document names CC0), `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `Apache-2.0`, `PostgreSQL`. The permissive ids are `NOTICE_REQUIRED`: a rule is incomplete unless the document carries the licence-text SHA-256 and the copyright notice (`license_text_or_copyright_notice_missing`). Original statements, attribution requirements, revision evidence (commit, tree SHA, blob SHA-1) and third-party exclusions are preserved per document. This authorizes implementation and candidate registration only; it is not corpus admission or a signed document review.

## Five programming-documentation sources prepared for integration (registered, NOT acquired)
Frames are committed `git ls-tree` listings (`research/f3b/frames/`, derivation in `research/f3b/make_frames.py`); each fetched file must hash equal to its git blob SHA-1; licence texts are content-addressed in `research/f3b/license-evidence/texts/`.

| source_id | repository @ pinned commit (tree) | licence | files | exclusions / notes |
|---|---|---|---|---|
| rust-book-72b2348 | rust-lang/book @ 72b2348d… (b22c8955…) | MIT elected from dual MIT/Apache-2.0 (both texts kept) | 103 | `SUMMARY`, `title-page`; third-party code packages in `COPYRIGHT` are outside `src/*.md` |
| rust-reference-b17be54 | rust-lang/reference @ b17be545… (987f9dda…) | MIT elected from dual | 112 | `SUMMARY`; no COPYRIGHT file at this commit |
| django-docs-0db8bf3 | django/django @ 0db8bf3d… (5432b478…) | BSD-3-Clause | 268 | `docs/releases`, `_ext`, `man`; `LICENSE.python` kept as evidence |
| numpy-docs-557a752 | numpy/numpy @ 557a752d… (f94d8098…) | BSD-3-Clause | 197 | `release/`, `license.rst`; `LICENSES_bundled.txt` covers code paths |
| postgresql-docs-d74a366 | postgres/postgres @ d74a366a… (41314a5b…) | PostgreSQL | 380 | release notes, `filelist`, `postgres`, `ref/allfiles`; SGML via `sgml_to_text` |

Extraction (`md_to_text`, `sgml_to_text`) and per-source candidate logs use the existing adapter `rina.data.scale.pyrepos`; use `scripts/f3_corpus.py --log-name <new version>` so an existing candidate log is never overwritten. The earlier PEP/devguide frames (`python-peps-02d07ca`, `python-devguide-7dcba58`) are unchanged.

## Disclosure
Before the second agent's existence was known, this work re-uploaded `archives/` and `MANIFEST.json` at the root of the private HF quarantine dataset `ferxalb/nightfall-zero-f3b-quarantine` in place (five archives, hashes in that manifest; HF git history keeps the earlier version). It will not be repeated: from here only new versioned, content-addressed manifests are produced, and the Corpus Intelligence agent should treat that root manifest as superseded-by-history, not as authoritative state.

## What the other agent should hand over for F3-B1 to run
A frozen F3-B snapshot (id, `manifest.json` SHA-256) staged in `nz-snapshots`; its tokenizer measurement (identity unchanged); the held-out validation families; a manifest listing those hashes. Until then the F3-B1 preflight cannot run and `N_new` is unknown (0 admitted documents).
