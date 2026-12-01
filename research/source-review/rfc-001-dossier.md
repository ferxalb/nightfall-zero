# RFC-001 source review dossier — English pilot candidates (prepared 2026-11-30)

**Status: PROPOSAL FOR HUMAN REVIEW. Nothing is approved, registered, or acquired.** No `ReviewDecision` exists; no reviewer identity is recorded; `data/registry/sources.yaml` is still empty;
approved corpus size = **0**. All quotes below were read by reader subagents on 2026-11-30 (second-hand; `[trunc]` = page truncated, remainder only machine-summarized). Not legal advice.

## Summary of recommendations

| Candidate | Evidence-based finding | Recommendation to owner |
| --- | --- | --- |
| Python docs (`docs.python.org`, pin `/3.12/`) | License is clear for prose (PSF License v2) and code examples (also 0BSD). Retention of PSF notice required. robots.txt permits 3.11+. PSF terms-of-use page not retrievable (404). | **Good pilot candidate**, subject to your reading of the PSF license text and the unverified terms page. |
| IETF RFCs (`www.rfc-editor.org/rfc/*.txt`) | Copying unmodified text is licensed; **modification/derivative works outside the IETF Standards Process are expressly not licensed** (TLP 5.0 §3.d.i); extracts need attribution + legends. Pre-Nov-2008 material may lack rights. No ML/AI statement found. | **Do not approve without an owner/legal decision** on whether normalization/tokenization/training is a "modification". If you proceed: only RFCs published ≥ 2009, IETF stream, keep legends. |
| OpenStax | **Unresolved contradiction**: FAQ says all content is CC BY-NC-SA; some GitHub repos are labelled CC BY 4.0; "An update on OpenStax licensing" page unreadable; `/terms` 404; robots.txt blocks `GPTBot` from `/books/`. | **Exclude from the pilot** until OpenStax's current license/terms are read directly per title (NC and SA terms need a decision for model training). |

## 1. Python documentation

- **Rights (docs.python.org/3/license.html, [trunc]):** "Python software and documentation are licensed under the Python Software Foundation License Version 2." and "Starting with Python 3.8.6, examples, recipes, and other code in the documentation are dual licensed under the PSF License Version 2 and the Zero-Clause BSD license." Footer on each page: "This page is licensed under the Python Software Foundation License Version 2."
- **Copyright holder:** "Copyright © 2001 Python Software Foundation. All rights reserved." (+ BeOpen, CNRI, Stichting Mathematisch Centrum historical lines) — `copyright.html`.
- **Conditions to check:** PSF license retention clause ("PSF's License Agreement and PSF's notice of copyright … are retained in Python alone or in any derivative version prepared by Licensee") — what that means for a *dataset/model* is a legal question for you. Third-party material (logos, theme) is not covered by the doc license: the pipeline's HTML extraction drops nav/header/footer (images are not extracted) but this must be confirmed per page.
- **Provenance/editorial:** Sphinx from reStructuredText in `python/cpython/Doc`; "entirely volunteer effort"; issues reviewed by a developer (`bugs.html`). No formal editorial board stated. Authorship per page: not given (contributors via repository history) → `author` would be "Python documentation contributors / PSF", **authorship evidence is weak** (will need your decision on whether collective authorship suffices under `admission_violations`).
- **Revisions:** URL alias `/3/` currently shows "3.15.2 documentation"; use an explicit version path (`/3.12/`) and record the cpython branch + commit. Footer "Last updated on Nov 29, 2026" was identical across pages → a site-build time, **not** a per-page revision marker.
- **robots (docs.python.org):** `Disallow: /dev`, `/release`, and `/2/`…`/3.10/`; no Crawl-delay, no Allow; nothing disallowed for 3.11+. `www.python.org/robots.txt` does not cover the docs host. **Automated-access terms:** PSF terms-of-use URL returned 404 — *unverified*.
- **Open questions for you:** (a) accept PSF-v2 + 0BSD as sufficient "reuse evidence" for training; (b) accept collective authorship; (c) confirm no extra terms exist at the PSF site (find the right page).

## 2. IETF RFCs

- **Governing text (TLP 5.0, effective 2015-03-25; landing page lists it "Current TLP" but says the Trust moved its assets to the IETF IPMC and the site "remains for historical purposes" → current authority must be re-confirmed at the IPMC site):**
  §3.c.i "to copy, publish, display and distribute IETF Contributions and IETF Documents in full and without modification"; §3.c.iii unmodified portions only with attribution, all legends retained, and a one-fifth trigger; §3.d.i **not granted**: "any license to modify IETF Contributions or IETF Documents, or portions thereof … in any context outside the IETF Standards Process"; §3.d.ii not granted: publishing without required legends/notices; §5.c Pre-5378 Material: Trust "shall not grant any third party the right to use such Pre-5378 Material outside the IETF Standards Process"; §8.a non-IETF streams (IAB/IRTF/Independent) are *not covered* by these terms.
- **Document legends:** RFC 9110 carries "Copyright (c) 2022 IETF Trust and the persons identified as the document authors. All rights reserved." plus the pre-2008 caution. **RFC 793 (1981) carries no copyright notice at all** → rights unknown → quarantine under project policy.
- **RFC 5378 §1(k):** "the text of an RFC is not altered once published in RFC form" — good revision story (immutable; errata live separately at errata.rfc-editor.org). §3.6 / §5.9 treat Informational and RFC-Editor-Contribution RFCs differently (internally inconsistent per reader).
- **AI/ML / bulk-use statement:** none found at IETF, RFC Editor About, or the rsync page (which offers `rsync -avz --delete rsync.rfc-editor.org::rfcs-text-only` with no usage terms).
- **robots:** `rfc-editor.org`: only `/rfc/authors/`, `/rfc/rerendered/`, `/rfc/v3test/` disallowed → `/rfc/rfcNNNN.txt` allowed; `ietf.org`: `/admin/`, `/search/`; `datatracker.ietf.org`: `/doc/pdf/`. No crawler-specific rules.
- **Provenance:** author names are in each RFC (strong authorship evidence); stream and status in the header. Canonical `https://www.rfc-editor.org/rfc/rfcNNNN.txt` verified to exist for 9110, 793, 5378, 8179.
- **Key issue:** this project's pipeline *normalizes* text (whitespace/NFC) and training creates a derivative artifact. TLP grants no modification rights outside the Standards Process. **A conservative reading blocks this use; an owner/legal decision is required before approving.** I have not made it.

## 3. OpenStax

- **Evidence:** FAQ: "All OpenStax content is licensed under Creative Commons Attribution-NonCommercial-ShareAlike (CC BY-NC-SA)"; attribution "found at the bottom of every page in the online view". `osbooks-introduction-python-programming` README: CC BY-NC-SA; other repos (`osbooks-physics`, `osbooks-statistics`) are labelled CC BY 4.0 by GitHub; most bundle repos are labelled "Other" (not a license statement). LICENSE files were **not** read. `/license` returned only the title "An update on OpenStax licensing"; `/terms` 404; help site empty.
- **robots.txt:** generic `*` disallows `/accounts … /errata /resources …` but not `/books/`; **`User-agent: GPTBot` → `Disallow: /books/`** — a signal about AI crawling intent, not a license term; our crawler is not GPTBot but the signal bears on a human decision.
- **Provenance/editorial:** "free, peer-reviewed materials"; written and reviewed by educators; errata accepted into "future versions". Edition/version identifiers not found on pages read; GitHub tags/commits unverified. Figure-level third-party licenses: not found.
- **NC/SA:** NonCommercial and ShareAlike obligations toward trained models are an unresolved legal question, plus the contradiction above.
- **Recommendation:** exclude from the pilot; if wanted later, read each title's repo `LICENSE`, the current license page, and use the GitHub source repos (tagged commits) rather than HTML crawling.

## 4. Document-level approval checklist (per document, human-completed)

URL + immutable revision/commit; hash; author evidence; rights evidence for *this document* (not just the source); legends retained; language; domain; synthetic status = not synthetic; reviewer name + date + reason. The schema (`admission_violations`) rejects blanks; I have recorded none.

## 5. Proposed (unsigned) source registrations — NOT in `data/registry/sources.yaml`

See `pilot-manifest.yaml`. `robots_reviewed`, `registered_by`, `registered_on` are intentionally left `PENDING_OWNER`; the registry loader would reject them as written, which is the intended fail-closed behaviour.

## 6. How the pilot will run after approval (not run in M01.3)

`rina.data.pilot.run_pilot(registry, source_id, urls, work_dir)` — acquires (pinned transport, robots fail-closed) → archives/quarantines → extracts → quality → exact/normalised/near-dup → review queue, and writes `pilot-report.json` with counts per stage; it cannot approve or snapshot. Contamination analysis cannot run until an evaluation reference set exists. Tested only with a fake transport (`tests/unit/test_pilot.py`).
