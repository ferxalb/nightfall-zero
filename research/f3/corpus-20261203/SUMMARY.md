# F3 corpus status (generated from stats.json; metadata only, no text)

## Stage counts (these five states are never merged)

| state | documents |
|---|---|
| acquired (all in quarantine) | 1,240 |
| of which review-eligible (no automatic problem; NOT reviewed) | 1,162 |
| human-reviewed | 0 |
| admitted | 0 |
| frozen in a snapshot | 0 |

Approved corpus size: **0**.

## Per source

| source | domain | inspected | pre-fetch rejected (no text downloaded) | acquired | review-eligible | eligible UTF-8 MB | est. tokens (low–high) | families | authors |
|---|---|---|---|---|---|---|---|---|---|
| cpython-docs-v3-10-0 | programming | 408 | 0 | 408 | 351 | 6.55 | 1,165,203–1,870,983 | 344 | 1 |
| govinfo-bills-118-scale | legal | 450 | 0 | 450 | 449 | 5.10 | 907,451–1,457,108 | 419 | 1 |
| pmc-oa-cloud | natural_sciences | 994 | 642 | 352 | 335 | 8.91 | 1,585,564–2,545,963 | 335 | 348 |
| standard-ebooks-github | narrative_essays | 328 | 298 | 30 | 27 | 12.49 | 2,223,096–3,569,658 | 27 | 27 |

## Domain composition of review-eligible text (F3-A provisional targets 35/30/20/15 %)

| domain | docs | UTF-8 MB | share | target share | est. tokens low–high | F3-A domain token target | eligible/target (low–high) |
|---|---|---|---|---|---|---|---|
| legal | 449 | 5.10 | 0.154 | 0.15 | 907,451–1,457,108 | 600,000 | 1.51–2.43 |
| narrative_essays | 27 | 12.49 | 0.378 | 0.3 | 2,223,096–3,569,658 | 1,200,000 | 1.85–2.97 |
| natural_sciences | 335 | 8.91 | 0.270 | 0.35 | 1,585,564–2,545,963 | 1,400,000 | 1.13–1.82 |
| programming | 351 | 6.55 | 0.198 | 0.2 | 1,165,203–1,870,983 | 800,000 | 1.46–2.34 |

Total review-eligible estimate: 5,881,316–9,443,714 tokens. UNMEASURED: utf8 bytes / 5.62 (F2 legal-corpus bytes-per-token from the bigram evaluation) as the low token count and / 3.5 (assumed conservative prose bound) as the high count. No tokenizer is fitted on quarantined data.

## Why documents are blocked (acquired but not review-eligible) and pre-fetch rejections

* **cpython-docs-v3-10-0** pre-fetch: {}; blocked after acquisition: {"pii_email": 20, "pii_phone": 2, "quality:too_short": 35, "third_party_rights_marker": 1}
* **govinfo-bills-118-scale** pre-fetch: {}; blocked after acquisition: {"near_duplicate_of_earlier_document": 1}
* **pmc-oa-cloud** pre-fetch: {"article_unavailable_or_unparsable": 5, "historical_ocr": 33, "license_not_cc_by_or_cc0": 418, "manuscript": 112, "not_pmc_open_access": 106, "published_after_genai_cutoff": 306, "retracted": 2}; blocked after acquisition: {"language_not_english": 3, "no_named_authors": 5, "quality:too_short": 6, "third_party_rights_marker": 2, "xml_license_disagrees_or_missing": 9, "xml_pub_year_after_cutoff_or_missing": 1}
* **standard-ebooks-github** pre-fetch: {"edition_modified_after_genai_cutoff": 52, "metadata_unavailable": 224, "original_publication_year_unverified_or_after_1930": 24, "translation_requires_translator_rights_review": 21}; blocked after acquisition: {"third_party_rights_marker": 3}

## Licenses and years

* **cpython-docs-v3-10-0** licenses (eligible): {"PSF-2.0": 351}; publication year (acquired): {"2021": 408}
* **govinfo-bills-118-scale** licenses (eligible): {"US-GOV-17-USC-105": 449}; publication year (acquired): {"unknown": 450}
* **pmc-oa-cloud** licenses (eligible): {"CC-BY-2.0": 70, "CC-BY-2.5": 6, "CC-BY-3.0": 24, "CC-BY-4.0": 231, "CC0-1.0": 4}; publication year (acquired): {"1980": 1, "1983": 1, "1987": 1, "1990": 1, "1994": 1, "2003": 1, "2004": 4, "2005": 3, "2006": 15, "2007": 14, "2008": 14, "2009": 13, "2010": 6, "2011": 14, "2012": 6, "2013": 15, "2014": 10, "2015": 5, "2016": 22, "2017": 19, "2018": 8, "2019": 29, "2020": 40, "2021": 38, "2022": 70, "2025": 1}
* **standard-ebooks-github** licenses (eligible): {"US-PD-pre-1931-publication": 27}; publication year (acquired): {"1597": 1, "1607": 1, "1764": 1, "1838": 1, "1861": 1, "1864": 1, "1872": 2, "1886": 1, "1891": 1, "1894": 1, "1897": 2, "1898": 1, "1902": 1, "1908": 1, "1909": 1, "1910": 1, "1912": 1, "1913": 2, "1914": 1, "1915": 1, "1916": 1, "1919": 2, "1920": 1, "1923": 3}

## Acquisition (from the write-once logs; quarantine = transport-level refusals, not review)

| source | requests logged | distinct raw files | raw bytes (distinct) | transport-quarantined |
|---|---|---|---|---|
| cpython-docs-v3-10-0 | 447 | 447 | 9,948,534 | 0 |
| govinfo-bills-118-scale | 452 | 452 | 9,427,102 | 0 |
| pmc-oa-cloud | 1521 | 1521 | 48,221,675 | 0 |
| standard-ebooks-github | 1097 | 1097 | 20,172,664 | 0 |

## Deduplication

Exact/normalised duplicates and near-duplicates are in the block reasons above. Near-duplicate: threshold 0.8, MinHash 128 perms / 32 bands, 75 LSH candidate pairs verified exactly, **1 verified pairs**, 0 oversize buckets skipped.

Recall vs the exact quadratic reference on a bounded sample (120 real documents + 160 test-only perturbed variants):

| threshold | exact pairs | 16x8 recall | 16x8 false | 32x4 recall | 32x4 false | 32x4 candidates |
|---|---|---|---|---|---|---|
| 0.5 | 115 | 0.409 | 0 | 0.957 | 0 | 165 |
| 0.6 | 75 | 0.613 | 0 | 1.000 | 0 | 165 |
| 0.7 | 38 | 1.000 | 0 | 1.000 | 0 | 165 |
| 0.8 | 23 | 1.000 | 0 | 1.000 | 0 | 165 |
| 0.9 | 0 | 1.000 | 0 | 1.000 | 0 | 165 |

Family grouping (documents that share a split): union of exact family keys (article / work / page / bill) and verified pairs with shingle Jaccard >= 0.25: 45 pairs from 15803 LSH candidates; family-size distribution (size: families) {"1": 1185, "2": 8, "3": 6, "4": 1, "8": 1, "9": 1}.

Held-out leakage (13-gram sharing of provisional validation/test documents with train; boilerplate = gram in >= 5 documents; material = >= 5% of the document's grams specific-shared with train): 43 of 194 held-out documents exceed 5 % total overlap; resolution rounds [{"linked_pairs": 0, "material_documents": 12, "round": 0}, {"linked_pairs": 12, "material_documents": 5, "round": 1}, {"linked_pairs": 17, "material_documents": 3, "round": 2}, {"linked_pairs": 20, "material_documents": 0, "round": 3}]; family links added to isolate material leakage: 20; after resolution max total overlap 0.219, max specific overlap 0.050. Benchmark contamination: not_run: no evaluation reference sets exist (never fabricated)

## Provisional splits (family- and source-aware, by character share; NOT frozen)

* **cpython-docs-v3-10-0**: docs {"test": 24, "train": 286, "validation": 41}; UTF-8 bytes {"test": 482721, "train": 5593776, "validation": 471945}
* **govinfo-bills-118-scale**: docs {"test": 39, "train": 375, "validation": 35}; UTF-8 bytes {"test": 542371, "train": 4176176, "validation": 381333}
* **pmc-oa-cloud**: docs {"test": 24, "train": 285, "validation": 26}; UTF-8 bytes {"test": 648234, "train": 7608040, "validation": 654599}
* **standard-ebooks-github**: docs {"test": 2, "train": 22, "validation": 3}; UTF-8 bytes {"test": 1411892, "train": 10013520, "validation": 1068392}

## Review packets (built; zero decisions recorded)

* `cpython-docs-v3-10-0`: 50 documents sampled (stratified, deterministic); decisions recorded: 0 files
* `govinfo-bills-118-scale`: 50 documents sampled (stratified, deterministic); decisions recorded: 0 files
* `pmc-oa-cloud`: 50 documents sampled (stratified, deterministic); decisions recorded: 0 files
* `standard-ebooks-github`: 27 documents sampled (stratified, deterministic); decisions recorded: 0 files
