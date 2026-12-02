# F2 pilot — GovInfo Congressional Bills, 118th Congress, introduced versions (ADR-0006)

Run 2026-12-02 UTC (local 2026-12-01) with `scripts/f2_govinfo_pilot.py`: local CPU only, pinned HTTPS transport, `robots.txt` enforced, ≥2 s per request, egress to `www.govinfo.gov` only. No paid infrastructure, no GPU, no training. **Approved documents: 0. Nothing in this directory is an approval.**

## Primary policy evidence (read directly by Claude Code on 2026-12-02 UTC; owner to re-confirm, ADR-0006 D4)
- https://www.govinfo.gov/about/policies, "Public Domain & Copyright Notice": quotes 17 U.S.C. §105 ("Copyright protection … is not available for any work of the United States Government"). Also: "public documents can generally be reprinted without legal restriction. However, Government publications may contain copyrighted material which was used with permission of the copyright owner." The second sentence is why `third_party_rights_marker` exists.
- GPO Bills XML User Guide (github.com/usgpo/bulk-data, `Bills-XML-User-Guide.md`): "In general, there are no restrictions on re-use of information in bills because U.S. Government works are not subject to copyright. GPO does not restrict downstream uses of bill data, except that independent providers should be aware that only GPO and its legislative branch data partners are entitled to represent that they are the providers of the official versions of bills." ⇒ never present corpus text as official.
- https://www.govinfo.gov/robots.txt: no `Disallow` covers `/content/` or `/sitemap/`. It lists the BILLS sitemaps used as the frame. No crawl-delay.
- Not read: any separate GovInfo terms-of-service page (none found linked from the policies page), and the legislative-branch data partners' own terms.

## Frame, sample, results (all numbers read from the files here)
| | |
|---|---|
| Frame files | `BILLS_2023_sitemap.xml` sha256 `cb113921…5321483` (13,354 ids); `BILLS_2024_sitemap.xml` `a489c569…6baa400d` (9,590 ids). 2025 lists 2 BILLS-118 ids; excluded. |
| Frame (introduced `ih`/`is`) | 18,592: hr 10,528 · s 5,566 · hres 1,494 · sres 494 · hjres 230 · hconres 127 · sjres 117 · sconres 36 |
| Sample (seed 20261201, floor 5) | 200: hr 96 · s 53 · hres 18 · sres 9 · hjres 7 · sjres 6 · hconres 6 · sconres 5 |
| Acquisition | 200 fetched, 200 archived, 0 acquisition-quarantined, 0 failures; raw 2,438,685 B (min 1,306, max 367,747) |
| Extraction | 200 ok (`rina-extract/0.1.0:html`); extracted text 2,401,221 chars (min 1,240, median 4,980, max 363,629) |
| Quality | 0 objective failures; heuristic flags: `repeated_lines` ×2 |
| Provenance checks | 0 problems: header/citation/version match, no rights marker, no private-bill marker. Independent grep of all 200 texts: 0 contain "copyright", "©" or "relief of". 2 contain "permission"; both are statutory text ("permission to borrow"), and they do not match the marker regex. Sponsor-line candidate found in 199/200 (misses committee-reported `S. Res. 48`) |
| Dedup | 0 exact, 0 normalised, 0 near-duplicate pairs (Jaccard ≥ 0.8); 200 distinct families |
| Records | 200 `DocumentRecord`s: `pending_review`, `needs_human_review`, `reviewer`/`license_id`/`author` = `unknown` |
| Review queue | 200 pending; stratified review sample of 50 in `review-sample.jsonl` |
| Contamination | not run (no evaluation reference set exists) |

A zero-problem result on 200 documents is evidence that the checks found no *marked* third-party material. It does not show that unmarked third-party text is absent. Raw and extracted text stay in `data/pilot/govinfo-bills-118/` (git-ignored, 9.9 MB). `RawStore.verify()` reported no problems for either the document store or the frame store.

**Volume (extrapolation, not a measurement):** mean 12,006 chars/doc × 18,592 frame docs ≈ 2.2×10⁸ chars for the whole 118th-Congress introduced-bill family. Token count is unmeasured (no tokenizer exists). The sample's size distribution is heavy-tailed, so this mean is unstable.

## Your review (R3), per document in `review-sample.jsonl`
Open the URL and the local extracted text `data/pilot/govinfo-bills-118/extracted/<document_id>.txt`. Check against RFC-001 §4: URL and revision (package id), hash, US-Government authorship (sponsor/committee line), no third-party copyrighted insert, no personal data beyond Members' names, English, not synthetic, and extraction faithful to the source. Record one `ReviewDecision` per document with `rina.data.quality.checks.ReviewQueue("data/pilot/govinfo-bills-118/review").decide(...)`. **Gate (ADR-0006):** any rights or authorship rejection ⇒ the family returns to quarantine.
