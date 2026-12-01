# Deduplication & contamination validation (M01.3 §7) — 2026-11-30

**Sample (substitute, NOT the RFC-001 corpus):** 328 authentic human-written Python source files = 120 relative paths sampled deterministically (SHA-256 order) from three locally installed CPython stdlibs (3.11.18: 115 files, 3.12.16: 103, Apple 3.9.6: 110), files <60 KB, excluding tests/site-packages. Chosen because it needs no acquisition, contains real code/boilerplate/short files, and gives ground-truth "same module, different edition" pairs (301). Read in memory only; no text stored. **It is code, not prose, and 328 documents; conclusions about English technical prose are not established.** Single run; no variance. Reproduce: `research/experiments/m01.3-dedup-eval/eval_dedup.py` (results in `results.json`). Median doc = 852 words (quartiles 142/852/2131); 18 docs <13 words, 9 <5 words.

## Exact reference vs LSH (word 5-shingles, exact Jaccard verification of candidates)
- Exact all-pairs: 53,628 pairs in **8.0 s**; process peak RSS 114 MiB. 
- LSH **precision is 1.0 by construction** (every candidate is verified with exact Jaccard) — it is not evidence of quality. Only **recall** and candidate volume are informative.
| MinHash (perms/bands×rows) | recall @0.6 / @0.8 / @0.9 | candidates | candidate precision before verify @0.8 | signature+bucket time | tracemalloc peak |
|---|---|---|---|---|---|
| 128 / 16×8 (current default) | 0.944 / **1.000** / 1.000 | 391 | 0.71 | 98.5 s | 1.5 MiB |
| 128 / 32×4 | 1.0 / 1.0 / 1.0 | 584 | 0.47 | 99.0 s | 1.8 MiB |
| 128 / 8×16 | 0.787 / 0.953 / 0.996 | 266 | 0.99 | 99.7 s | 1.2 MiB |
| 256 / 32×8 | 0.982 / 1.0 / 1.0 | 441 | 0.63 | 195.4 s | 2.8 MiB |
| 256 / 64×4 | 1.0 / 1.0 / 1.0 | 625 | 0.44 | 194.6 s | 3.4 MiB |
Findings: at the 0.8 threshold the default reaches recall 1.0 here, but at 0.6 it misses 5.6% — the band configuration's S-curve midpoint (~0.71) sits near the operating threshold, so recall degrades for lower thresholds. **Runtime: signatures cost ≈0.3 s/document at 128 permutations in pure Python (≈100 s for 328 docs) — ~12× slower than exhaustive exact comparison at this scale (8 s)**; LSH only pays off beyond roughly 10⁴ documents and the current implementation would need numpy/native hashing before then. (tracemalloc excludes shingle sets and the interpreter; RSS 114 MiB covers the whole run.)

## Sensitivity of the 0.8 Jaccard threshold (exact)
| threshold | pairs | recall of same-module/different-edition pairs | share of pairs that are *different* modules |
|---|---|---|---|
| 0.5 | 511 | 0.930 | 45% |
| 0.6 | 338 | 0.924 | 18% |
| 0.7 | 293 | 0.894 | 8.2% |
| **0.8** | 277 | **0.841** | 8.7% |
| 0.9 | 241 | 0.751 | 6.2% |
| 1.0 | 168 | 0.508 | 8.9% |
Edition-pair similarity deciles (10/25/50/75/90%): 0.69 / 0.90 / 1.0 / 1.0 / 1.0. **48 of 301 edition pairs (16%) fall below 0.8**, i.e. 0.8 does not link them into one family — a split-leakage risk, to be handled by explicit family keys (`manual_groups`), not by lowering the threshold (0.5 still misses 7% yet admits 45% unrelated pairs).

## Failure modes observed
- **Short/empty documents:** 24 different-module pairs reach ≥0.8; 62.5% involve a document with <50 words; empty `__init__.py` files (0 words) of different packages have Jaccard **1.0** (shingles of padded empty text coincide) while the same empty file vs a populated edition scores 0.0. Fix needed: minimum-length guard before similarity; treat <k-word documents by exact hash only.
- **Repeated boilerplate / templated code:** `encodings/cp861.py` vs `cp865.py` (3,973 words) similar at 0.851 — near-identical generated tables are "duplicates" by Jaccard although they are distinct works; boilerplate headers will inflate similarity in docs with long common preambles (not measured on prose).
- **Alternate editions:** only 84% linked at 0.8; changes spread through a file keep many shingles but code reformatting/renames break 5-shingles quickly.
- **Code examples:** whitespace/punctuation are stripped by `normalize_for_dedup`, collapsing distinct code tokens; its effect on code-vs-prose docs was not isolated.

## 13-gram contamination convention (experimental, not an optimum)
Reference = 3.9 stdlib files; scan = newest edition's version of the same modules (107 docs; overlap here is *true* shared text, so "flagged" is the correct outcome):
| n | docs with 0 n-grams (undetectable) | flagged any overlap | flagged ≥50% |
|---|---|---|---|
| 5 | 3 | 104 | 104 |
| 8 | 4 | 103 | 103 |
| **13** | **5** | 102 | 99 |
| 20 | 5 | 102 | 97 |
| 30 | 8 | 98 | 87 |
Takeaways: documents shorter than n words (5 of 107 at n=13) produce **no** n-grams and are structurally invisible to the scan; larger n lowers sensitivity to lightly edited copies (≥50% flags fall 104→87 from n=5→30). No false-positive rate was measured (no negative control against an unrelated reference set, and **no evaluation reference set exists in the project**), so the n=13 choice remains a convention.

## Not established
Performance on real English prose/RFCs/docs; behaviour at ≥10⁴ documents; sensitivity to the shingle size k=5; effect of HTML boilerplate after extraction; any contamination false-positive rate. Re-run this script on the pilot corpus after approval.
