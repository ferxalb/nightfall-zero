# Nightfall Zero corpus on Hugging Face

**Primary Nightfall Zero dataset:** `https://huggingface.co/datasets/ferxalb/nightfall-zero-corpus` (private; held under the HF account `ferxalb`; project owner: Enosis Labs, Inc., a United States startup, per the owner's statement). Created 2026-12-03 from frozen snapshot `1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb`: 1,162 admitted documents, **United States rights scope only**, owner-approved by blanket statement (item-level checklist not attested; see `corpus-20261203/frozen/README.md`). It is a *copy for convenience*. The authority is the repo evidence (signed rules, decision logs, manifests, `freeze-report.json`) plus the frozen snapshot; training still reads only `rina.data.snapshots.load_snapshot`, never these JSONL files.

Nightfall Zero has one corpus. Publish every expansion in this repository and identify releases by version and frozen snapshot ID. F3-A and F3-B are historical labels. The owner approved the documents under `candidates/` for inclusion in the corpus. Admission status determines which documents can enter a training snapshot. See the [data policy](../data-policy.md#primary-corpus-on-hugging-face).

## Layout

`data/{train,validation,test}-NNN.jsonl` (≤ 8 MB shards, sorted by `document_id`; fields = the schema-v2 record + curated `text`), `ATTRIBUTION.jsonl` (per-document author, license, attribution, URL), `snapshot-manifest.json`, `tokenizer-manifest.json`, `tokenizer-measure.json`, `baselines-validation.json`, `README.md` (dataset card with scope and caveats). No binaries (the hub rejects them without Xet): the SentencePiece model lives in the private artifact archive (`ARCHIVE.md`) and is reproducible from the train split by `rina.data.learning.tokenizer.fit`.

## Faster future sessions (no re-acquisition, no 5-minute audits)

1. Auth: a Hugging Face write token is saved as an environment credential (the proxy injects it; scripts send a placeholder). Outside this environment set `HF_TOKEN`. The Modal-held token is not reachable from a session.
2. `python scripts/f3_hf.py pull` restores `data/f3/hf/` (~48 MB) in seconds; `python scripts/f3_hf.py verify` re-hashes every curated text against its `curated_sha256`.
3. To rebuild the frozen parquet snapshot or tokenizer without the HF copy use the artifact archive in `ARCHIVE.md`. Remember: the reference loader's quadratic duplicate audit costs ≈ 5 min per call at 1.2 k documents (measured 281–293 s); memoise it per snapshot when calling `fit`/`measure`/baselines repeatedly.

## Growing the corpus

Never edit a frozen snapshot or its shards in place. Each growth step is a **new corpus version**:

1. Acquire into quarantine with the existing pipeline (`scripts/f3_corpus.py acquire ...`, new frames or more windows of the same frames; resumable, write-once raw store). Add sources only via `data/registry/sources.yaml`.
2. `scripts/f3_process.py` (dedup against the *whole* admitted+candidate set, families, leakage isolation), then packets via `scripts/f3_review.py consolidated`, human review, new signed rules (`f3_admit.py draft`), `f3_freeze.py`.
3. New snapshot id → `f3_hf.py build <snapshot>` then `push --message "v2: +N docs, snapshot <id>"`. Keep older versions reachable via HF git history (tag each version: `v1` = snapshot 1c148df3…); record the new id, counts and tokenizer in `corpus-<date>/frozen/`.
4. Keep splits stable: documents already in validation/test never move to train; new families are assigned by the same source- and family-aware rule against the full set. A tokenizer refit changes token identities, so it starts a new training lineage (never mix checkpoints across tokenizers).
5. Scale considerations: ~~the 5,000-document reference loader and its quadratic audit~~ (**done 2026-12-03**: `rina.data.scale.audit` / `rina.data.learning.scalable.verified_rows_scalable`, validated against the exact reference in `research/f3b/audit-validation.json`; PMC continuation must start at `--first-window 170`, F3-A used windows 0..169), pure-Python MinHash (≈ 10⁸ words), `GramStore`/leakage sqlite size, shard count (HF commit API via base64 is fine to ~100 MB per commit; use several commits or `huggingface_hub` + Xet beyond that, which needs a dependency decision), and the measured source and domain shares of each release.

## Expansion priorities for the next release

The frozen reference has 1,162 admitted documents and 6,660,568 BPE tokens
in train. The Genesis mix targets 45% narrative, 35% programming, 18% natural
sciences and 2% legal. The table uses the same tokenizer and assumes all
820,922 historical legal train tokens stay in train. That sets the minimum
at 41,046,100 train tokens before any additional legal material.

| Domain | Current train tokens | Target at 41.05M | Additional train tokens |
| --- | ---: | ---: | ---: |
| Narrative and essays | 2,696,943 | 18,470,745 | 15,773,802 |
| Programming | 1,357,950 | 14,366,135 | 13,008,185 |
| Natural sciences | 1,784,753 | 7,388,298 | 5,603,545 |
| Legal | 820,922 | 820,922 | 0 |

1. **Narrative.** Review the existing Standard Ebooks candidates and expand the registered collection with US public-domain novels, stories and essays. Track author and work families, exclude duplicate editions and verify edition-level provenance.
2. **Programming.** Review the existing Python PEP and Developer's Guide candidates. Acquire the registered Rust Book, Rust Reference, PostgreSQL, Django and NumPy frames with the [Go intake](../../tools/firecrawl-intake/README.md). Preserve file, revision and license evidence. Register further sources based on the remaining token gap after deduplication.
3. **Natural sciences.** Start with the 558 PMC candidates already awaiting technical admission. Continue from the last inspected windows, with article-level reuse evidence and distinct subject and source families.
4. **Legal.** Keep the existing train volume for this budget. A Firecrawl fidelity sample can use registered GovInfo HTML already represented in the review workflow. Additional legal train tokens increase the required total by 50 tokens per legal token at the 2% target.

The release manifest lists 1,498 candidates pending technical admission. Measure their contribution after deduplication, review and split assignment. Sources: [canonical release manifest](https://huggingface.co/datasets/ferxalb/nightfall-zero-corpus/blob/7422bfa80e31010daca29c901007f47abcf8232d/release-manifest.json), [tokenizer measurement](https://huggingface.co/datasets/ferxalb/nightfall-zero-corpus/blob/7422bfa80e31010daca29c901007f47abcf8232d/tokenizer-measure.json), [registered programming sources](../f3b/integration.md).

### Go inventory screening

Against the 1,162 admitted documents, the refreshed local inventory flagged
412 exact and six likely near duplicates. Fifty-five flags matched validation
or test documents. The remaining candidate volumes below include the refreshed
PEP log and a small additional PMC batch. These figures measure UTF-8 bytes
before human review and split assignment.

| Domain | Candidates remaining | UTF-8 MB |
| --- | ---: | ---: |
| Narrative and essays | 21 | 11.37 |
| Programming | 670 | 9.45 |
| Natural sciences | 565 | 15.92 |
| Legal | 793 | 8.49 |

The refreshed Python inventory changes the acquisition priority. Review the
existing PEP material while expanding narrative across distinct authors, works
and editions. Keep the legal pool available for review and keep new legal
material outside the current training allocation. Verify each screened pool
with the full release audit before counting it toward the mix.

The Go pinned intake separately archived 100 documents across Rust Book,
Rust Reference, PostgreSQL, Django and NumPy. These documents still need
extraction and review before inclusion in the candidate totals above. See the
[Go intake guide](../../tools/firecrawl-intake/README.md).

## Maintenance

* **Rights:** every record carries its license and attribution; CC BY reuse requires showing them. If a rightsholder objects or a document is found to be non-compliant: reject it in a new decision, release a new version without it, delete it from HF history if needed, and log it in `corpus-<date>/`. US-only scope must stay on the dataset card; widening it needs a rights review per source.
* **Integrity:** `SHA256SUMS` in each `corpus-<date>/` directory; `f3_hf.py verify` after every pull; CI (`f3-validate`) covers rules, curation and freeze logic on test fixtures only.
* **Access:** keep the dataset private; the token is a credential of the environment, never in Git. Rotate it in HF settings if exposed.
* **Docs to touch on every version:** this file, `README.md` status table, `ARCHIVE.md` (artifact copy), dataset card.

## Related private repositories (2026-12-03)

* Model repo `ferxalb/nightfall-zero-f3a-checkpoints` (private): the three F3-A checkpoints, uploaded only by the owner-authorized job `infra/modal/f3eval.py::save_hf`; `python scripts/f3_hf_ckpt.py verify|pull`.
* Dataset repo `ferxalb/nightfall-zero-f3b-quarantine` (private): QUARANTINED, unreviewed F3-B acquisition (raw store, extracted text, candidate logs). Not admitted, not signed, not a training source; see `research/f3b/README.md`.
