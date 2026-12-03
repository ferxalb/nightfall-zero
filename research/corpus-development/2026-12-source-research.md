# RiNA corpus development — source and baseline evidence

Research date: 2026-12-03 UTC  
Repository snapshot: `main` commit `3544f6d`  
Working branch: `corpus/rina-language-acquisition-2026-12`  
Scope: corpus sources, provenance, rights, extraction, and measurements only. No architecture, training, checkpoint, or tokenizer changes.

## Executive finding

The corpus baseline and source adapters are substantial, but no authentic dialogue source is registered or represented as a separately measured domain. The frozen F3-A training split has 6,659,600 unique supervised positions. The existing private F3-B quarantine report contributes an estimated 2,494,188 unique positions after its recorded deduplication pass, all in legal and natural-science domains and before quality, PII, rights review, admission, or freeze. Its cumulative best case is 9,153,788 positions, leaving 5,846,212 to F3-B1 (15M). That is a candidate upper bound, not admitted data.

The most promising spoken-language bulk source investigated here is OANC: its official contents page lists 3,217,772 spoken words in 2,410 files, including telephone conversations and Charlotte narratives/interviews. It is not ready to acquire. The OANC website's unrestricted-use statement conflicts in scope with the included text-provider EULA and its distribution limits; the current collection page also lists components not named in that EULA's appendix. The terms need authoritative resolution before registration or use.

The provisional targets in the directive are experimental cumulative shares: 30% conversation, 20% scientific/factual, 20% programming/technical, 15% narrative/general prose, 10% education/explanation, and 5% legal/institutional. No target is treated as an admission quota or an established optimum. Keep a Foundation collection for causal language pretraining and an independently provenance/split-tracked Interaction collection of authentic human question-answer and multi-turn interactions for possible later use. Neither should be trained automatically here; there is no assistant-role relabeling or assistant-specific loss mask.

The existing environment cannot currently recover the prior F3-B archive or safely receive new licensed text. No HF credential or local cache is present; Hugging Face is outside the enforced outbound allowlist and direct access returns a 403 tunnel denial. The runtime status does not establish a US processing/storage region. No new licensed content was downloaded, and no corpus rows were fabricated. Existing project adapters and quarantined artifacts remain unchanged.

## Repository and policy evidence

- `CLAUDE.md` requires unknown provenance/rights/authorship to remain quarantined; acquisition does not approve; training reads only verified snapshots; corpus text stays out of Git; the admitted F3-A copy is private and US-scope only.
- [ADR-0006](../decisions/ADR-0006-source-family-review.md) requires a registered, narrowly framed source, archived frame, per-document provenance checks, a stratified human sample, and a human-signed rule. A source registration alone permits quarantine acquisition only.
- [ADR-0007](../decisions/ADR-0007-f3-corpus-scaling.md) records the existing source set and license-specific exclusions. It predates this request's B1/B2/B3 staging, so its 40M F3-B number is historical and not the active milestone sequence here.
- [the source registry](../../data/registry/sources.yaml) contains PMC OA Cloud, pinned CPython 3.10 docs, Standard Ebooks, and GovInfo bills. OANC, NARA interviews, NASA mission transcripts, Ubuntu IRC logs, and the new language-doc sources below are not registered.
- PDF extraction is not supported by the current corpus pipeline. The NASA and NARA candidates therefore need a source and extractor policy decision before any content acquisition.

## Measured F3-A baseline

Measurements are from the committed frozen F3-A tokenizer report and F3-B tokenizer comparison (`research/f3/corpus-20261203/frozen/tokenizer-measure.json`, `research/f3b/tokenizer-eval.json`). Token shares are from the frozen tokenizer, not byte estimates.

| F3-A train domain | UTF-8 bytes | byte share | frozen BPE tokens | token share | documents |
|---|---:|---:|---:|---:|---:|
| legal | 4,073,426 | 14.9% | 820,922 | 12.3% | 375 |
| narrative and essays | 10,013,520 | 36.7% | 2,696,943 | 40.5% | 22 |
| natural sciences | 7,608,040 | 27.9% | 1,784,753 | 26.8% | 285 |
| programming | 5,593,776 | 20.5% | 1,357,950 | 20.4% | 286 |
| **Total** | **27,288,762** | **100%** | **6,660,568** | **100%** | **968** |

The frozen snapshot has 1,162 documents across train/validation/test. The table's 6,660,568 train BPE pieces yield 6,659,600 unique supervised positions because packing excludes one initial context token per train document. Aggregate train coverage is 1.0, with 0 unknown tokens and 0 round-trip failures; aggregate UTF-8 bytes per BPE piece is 4.097. The current evidence has four domain labels and no separately measured `conversation` or `education` domain. That does not establish that the narratives contain no character dialogue; it establishes that authentic dialogue is not isolated, typed, or measured. Current F3-A validation has 655,555 BPE pieces (655,450 supervised positions); it remains the common historical reference. The tokenizer is SentencePiece BPE, vocab 8,192, SHA-256 `29302e67cef72d13d06eb02f5089d1a4627ec34bd748c6c64d7a5ceb2917bfd9`.

## Existing F3-B candidate accounting

From committed `research/f3b/novelty.json` and `research/f3b/tokenizer-eval.json`:

| Measure | Recorded value | Interpretation |
|---|---:|---|
| Candidate documents | 1,120 | Existing quarantine; not local in this environment |
| Frozen-tokenizer pieces | 5,277,985 | 22,649,499 bytes; 0 unknowns and 0 round-trip failures |
| Candidates flagged duplicate/near-duplicate against F3-A | 406 | Checked against all 1,162 F3-A split documents |
| New after recorded exact/near-dedup | 714 documents | Not equivalent to rights or quality approval |
| New unique supervised positions after dedup | 2,494,188 | Before PII, quality, rights review, signed rule, and freeze |
| New positions by domain | 1,127,339 legal; 1,366,849 natural sciences | No new programming or narrative positions in this audit |
| F3-A plus this candidate upper bound | 9,153,788 | Leaves 5,846,212 to B1, 15M |

| Cumulative milestone | F3-A admitted positions | F3-A + existing F3-B candidate upper bound | Upper-bound gap |
|---|---:|---:|---:|
| B1: 15M | 44.4% | 61.0% | 5,846,212 |
| B2: 25M | 26.6% | 36.6% | 15,846,212 |
| B3: 40M | 16.6% | 22.9% | 30,846,212 |
| C: ~111.5M (authorization later) | 6.0% | 8.2% | 102,346,212 |

Only the F3-A column is admitted and frozen. The 9,153,788 column includes unreviewed quarantined candidates and must not be described as admitted or used for training.

The novelty audit records no candidate-to-candidate near-duplicates; it uses word 5-shingles and exact Jaccard verification at 0.8. This does not certify benchmark contamination: no external benchmark-contamination reference collection is recorded in the repo. Current branch did not run or inspect any model test content.

The last archived candidate tokenizer measurement shows 100% character coverage, no unknown tokens, no round-trip failures, and frozen tokenizer identity unchanged. These are compatibility results for those existing candidates only. They do not apply to sources not yet acquired.

## Spoken and conversational sources

### Open American National Corpus (OANC) — highest-volume human-dialogue lead; blocked on rights resolution

Primary evidence:

- [Open ANC data page](https://anc.org/data/oanc/) states the Open ANC is a roughly 15M-word subset and “unrestricted in terms of usage and redistribution,” including commercial development.
- [Official contents page](https://anc.org/data/oanc/contents/) lists 2,410 spoken files / 3,217,772 words: 2,307 Switchboard files / 3,019,477 words, plus 93 Charlotte files / 198,295 words. Its prose separately says 2,320 Switchboard conversations, so the count basis differs and needs reconciliation before reporting row yield.
- The contents page describes Switchboard as spontaneous, telephone, 2-person conversations averaging six minutes, and says ANC merged the two sides by timestamp into complete conversations. Speaker metadata includes dialect, age band, gender, and education. It describes Charlotte as 95 narratives, conversations, and interviews, while the table lists 93 files.
- [Download page](https://anc.org/data/oanc/download/) offers bulk archives. The migration repo's [release manifest](https://github.com/nancyide/anc-website/blob/main/migration/download-manifest.json) identifies `OANC-1.0.1-UTF8.zip` as 334,161,342 bytes with SHA-256 `1a5c37b0227c176d2c5a00f23721e70e7489782e31ba14e58e47f56eff04d24f`. The release is a 2026 mirror migration, not evidence that every underlying text was authored or modified in 2026. The historical ANC pages are dated 2002–2015.
- [Bundled OANC text-provider EULA](https://github.com/nancyide/anc-website/blob/main/site/OANC/license.txt) says the copyrights in source segments remain with their authors or designees; permits use under a non-exclusive, non-transferable, perpetual worldwide license; requires displaying the EULA and contributor/publisher attribution when distributing unmodified or transparently modified text; and says semantically “substantially modified” material may not be reproduced or distributed without prior written permission. Its Appendix I lists eight content groups and rights holders. The current contents page includes Charlotte, the 9/11 report, PLOS, and other items that are not clearly enumerated in that appendix. The exact reach of this EULA versus the current site's broad unrestricted-use statement is unresolved.

**Disposition:** do not register, acquire, or assign a new license id yet. Obtain authoritative clarification for the exact archive/version and each component, including how model training and model/dataset distribution fit the EULA. Keep Switchboard and Charlotte as distinct candidate families/content types. Plan to retain original turn order, exact utterance text, speaker IDs (or stable neutral IDs), timestamps when present, and interview vs natural-dialogue labels. Inspect transcripts for direct identifiers and sensitive personal data; corpus-level demographic bands are not automatically safe to retain.

### National Archives White House Transition Interviews — clearest transcript-rights statement; PDF extractor gate

The [NARA interview index](https://www.archives.gov/presidential-records/support-to-the-white-house/transitions/interviews) says transcripts are deeded to the U.S. Government, in the public domain, and that interviewees deeded the transcripts to a chosen presidential library. Its [copyright and citation page](https://www.archives.gov/presidential-libraries/research/transition-interviews/copy-rights.html) supplies interviewee, interview date, interviewer, NARA, and White House Transition Project citation fields. The interviews cover former White House staff from Nixon through Clinton; they are authentic historical interviews, not casual conversations or generic assistant interactions. The index links PDF transcripts. Rights look promising per the archive's explicit deed statement, but individual record attribution, exact transcript file hashes, extraction quality, third-party inserts, family grouping, and PII still need per-document checks. No PDF extraction dependency is currently approved or implemented.

**Disposition:** proposed source only; no registration/acquisition. If policy permits a PDF parser, start with a very small official NARA PDF set, preserve interviewer/interviewee labels and turn order, and quarantine OCR/scan failures. Do not fabricate assistant roles.

### NASA Mercury/Gemini/Apollo mission transcripts — authentic technical dialogue; PDF and rights-by-file gates

NASA's [official mission transcript page](https://www.nasa.gov/history/mission-transcripts-mercury-gemini-and-apollo/) describes 80 scanned transcripts totaling approximately 45,000 pages, including mission-control/crew transmissions and onboard recordings. It distinguishes PAO commentary, technical air-to-ground, onboard voice recorder, and lunar-module recorder versions; several overlapping versions create strong family-level duplicate risk. NASA's [Media Usage Guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/) say NASA material is generally usable with attribution and no implied endorsement, but NASA may host third-party copyrighted material and its permission does not grant downstream rights in that material. No individual transcript-by-transcript rights inventory or machine-readable transcript has been verified here. The corpus is narrow, procedural and technical; it contributes clarification, repair, requests, and responses, but is not broad everyday language.

**Disposition:** proposed source only; no PDF acquisition until extractor/policy and page-level rights exclusions are approved. If later admitted, retain each mission/variant as a family and do not count near-identical PAO/technical copies twice.

### Ubuntu IRC / Ubuntu Dialogue Corpus — exceptionally high dialogue yield; rights and privacy unresolved

Lowe et al., [SIGDIAL 2015](https://aclanthology.org/W15-4640/), describe a human-human technical-support dataset built from Ubuntu IRC logs (2004–2015): 930,000 dialogues, 7.1M utterances, about 100M words, minimum three turns, mean 7.71 turns. The paper's disentanglement method pairs a questioner with each responder; it notes duplicated initial questions when there are multiple answers, and that timestamps are not used to split conversations spanning hours or days. These are important continuity and duplication issues for any re-extraction.

Rights evidence conflicts. Ubuntu's [community IRC help page](https://help.ubuntu.com/community/InternetRelayChat) says official Ubuntu channel logs are public domain. The current [Ubuntu logs header](https://irclogs.ubuntu.com/HEADER.html) identifies the archive but gives no license. A contemporaneous [Ubuntu IRC log discussion](https://irclogs.ubuntu.com/2010/04/25/%23ubuntu-meeting.html) includes participants disputing that the logs are public domain and says they were not released with specific license terms. A later derived dialogue dataset and a community wiki assertion are not substitutes for consent/license from original authors. Public visibility also does not establish consent for model training; usernames, emails, shell paths, hostnames, support incidents, and personal disclosures may occur.

**Disposition:** do not acquire or use until Ubuntu/log operators provide authoritative rights terms and an appropriate privacy basis. Do not rely on Common Pile's attribution of public-domain status. If cleared, process original logs into source-faithful threads, retaining usernames only as nonidentifying stable speaker IDs, removing unsuitable personal data via existing gates, and grouping each original thread/day/source family together. Categorize as `technical_conversation`.

### Existing Standard Ebooks and Project Gutenberg leads

Standard Ebooks' [about page](https://standardebooks.org/about) says the underlying source text is believed to be U.S. public domain and its own editorial contribution is dedicated under CC0 1.0. Its [collection policy](https://standardebooks.org/contribute/collections-policy) explicitly limits selection to U.S. public-domain books and warns that this may not hold elsewhere. RiNA's existing Standard Ebooks adapter checks per-work metadata, language, translation status, edition-modified date, and original publication year; it is the correct starting point. The latest F3-B novelty report contains 10 Standard Ebooks candidates and flags all 10 as duplicates; however, the committed `run-se.json` says 22 were acquired. Reconcile the candidate/novelty manifest coverage before counting any incremental Standard Ebooks yield. It is a general-language source, not a substitute for natural conversation.

Project Gutenberg's [terms](https://www.gutenberg.org/policy/terms_of_use.html), [robot access rules](https://www.gutenberg.org/policy/robot_access.html), and [mirror guide](https://www.gutenberg.org/help/mirroring.html) identify a machine-readable catalog/index, official mirror routes and robot guidance for bulk retrieval. The official policy warns against automated access to the main website and gives no assurance of rights outside the U.S. Individual ebook licensing/trademark terms and U.S. public-domain status must be checked per book; do not treat the whole catalog or Project Gutenberg's trademark/license as a universal text license. The older repo log says its particular Project Gutenberg requests returned HTTP 503; this review read the official terms, but did not retry a bulk transfer. If registered later, retrieve an authorized catalog/mirror manifest first, filter individual work metadata, pin the exact ebook revision, and preserve author/editor/translator and embedded rights notices.

### Open education and general instructional material

- OpenStax's current [licensing article](https://help.openstax.org/s/article/Licensing-information-of-OpenStax-textbooks) says its textbooks are generally CC BY-NC-SA 4.0, which conflicts with RiNA's prohibition on noncommercial/share-alike licenses. Some individual books explicitly show CC BY 4.0 in their own preface, so a prospective source must be a work-level whitelist rather than accepting or rejecting from a site default. No OpenStax bulk data is eligible on its general terms.
- LibreTexts' own book prefaces show varied CC BY, CC BY-SA, and CC BY-NC-SA conditions. A general page saying “CC BY unless otherwise indicated” is not enough; use only per-book/per-section CC BY or U.S.-public-domain pages with contributors, attributions, embedded media exclusions, and revision identified. It is a plausible source for explanations if those terms and extraction routes are individually verified and registered.
- Common Pile describes DOAB, Pressbooks, OERCommons, and LibreTexts as sources, sometimes using CC BY-SA. Those are discovery leads only; collection metadata does not resolve individual underlying authorship, license, figures, embedded quotations, or third-party content. The Common Pile paper's source choices do not amend RiNA's allowlist.

### Santa Barbara Corpus and academic spoken data

UCSB's [Santa Barbara Corpus page](https://linguistics.ucsb.edu/research/santa-barbara-corpus-spoken-american-english) describes naturally occurring American speech across conversation, telephone, classroom, work, sermons, and storytelling. Its displayed license is CC BY-ND 3.0 US. Because share-alike/no-derivatives conditions are not approved in the project allowlist, this is a **rights exclusion** despite strong dialogue relevance. Other academic conversational corpora need a fresh original license and participant-consent review; access for research/teaching alone is insufficient.

## Common Pile v0.1 as a discovery index, not a license grant

The [Common Pile paper](https://arxiv.org/abs/2506.05209) was published in the NeurIPS 2025 Datasets and Benchmarks Track. It describes an 8TB collection from 30 sources and evaluates 7B parameter Comma models at 1T and 2T tokens; it is vastly larger than RiNA (5.58M parameters). The paper is useful for source discovery and explicit per-source provenance patterns, not for adopting its mix or assigning a dataset-level license to source documents.

Relevant findings and limits:

- It emphasizes that a corpus-level ODC-By notice does not license underlying individual web documents, excludes LLM-generated text, and acknowledges residual license laundering / unclear third-party excerpts.
- It treats StackExchange Q/A, comments, and answers as one thread, preserving order; the underlying CC BY-SA license is not in RiNA's approved set, so these sources are not currently eligible.
- Its GitHub issues/PR comments were restricted by repository license and bot filtering. A repo license does not necessarily clear embedded third-party text, personal data, or a conversation's contextual privacy; no bulk repository collection is proposed here.
- It characterizes Ubuntu-hosted IRC as public domain, but this conflicts with source-level rights evidence noted above. Exclude until verified with the original rights holder/operator.
- It includes PEPs, openly licensed OERs, public-domain books, selected government sources, and arXiv abstracts. Each remains a discovery lead only: verify the original page/document's author, date, license, license scope, third-party content, and current terms independently.
- Its authors trained 7B models and built extensive filtering/rebalancing stages. Their results cannot establish optimal byte/token mixtures, heuristics, or learning effects for a 5.58M recurrent MoE; diagnostic scores here must be measured directly.

## Technical/documentation leads

The existing pinned CPython 3.10 documentation source is already registered and rights-checked; its existing extraction/admission evidence must be reused rather than reacquired. A few source-specific leads have primary official terms worth registering only after owner approval:

| Lead | Official rights evidence | Safe current scope / issue |
|---|---|---|
| Python Enhancement Proposals | [PEP 1](https://peps.python.org/pep-0001/) sets a dual public-domain/CC0-1.0 rule for new PEPs; older documents need per-PEP inspection. | Candidate for version-pinned, per-PEP extraction. Exclude or quarantine any exception; use original author/date/PEP revision. |
| Go language site | [Go copyright page](https://go.dev/copyright) says site text is CC BY 4.0 and code is under BSD terms; [Go LICENSE](https://go.dev/LICENSE) is BSD-style. | Split prose and code attribution/rights or omit code excerpts until the schema can preserve both. Pin an archived release; current-site text may have post-cutoff revisions. |
| PostgreSQL docs | [PostgreSQL license](https://www.postgresql.org/about/licence/) expressly permits use/copy/distribution of the documentation subject to retaining notice and disclaimers. | Strong technical-prose candidate; acquire version-pinned DocBook/XML/HTML, preserve examples and license notice, inspect embedded third-party material. |
| Rust books/reference | The [Rust Book source copyright](https://github.com/rust-lang/book/blob/main/COPYRIGHT) says Apache-2.0 or MIT, at the reader's option. | Human-authored chapters and code examples may be valuable, but `Apache-2.0` and `MIT` are not in the current admission allowlist. Needs owner approval of license identifiers and a pinned release before registration. |
| WHATWG HTML Living Standard | WHATWG's [IPR policy](https://whatwg.org/ipr-policy) says Living Standards and Review Drafts are CC BY 4.0; the current [HTML standard](https://html.spec.whatwg.org/) changes continuously and was updated after the cutoff. | Strong explanatory standards prose under an existing CC-BY identifier. Only a pre-2022-11-30 revision can satisfy the project convention; verify revision-level contributors and any third-party material/code examples, then register a pinned source. |
| MDN Web Docs | MDN's [copyright guidance](https://developer.mozilla.org/en-US/docs/MDN/Writing_guidelines/Attrib_copyright_license) says prose is CC BY-SA 2.5 or later and code samples are CC0. | Exclude CC BY-SA prose; possible code-only CC0 snippets would lose the surrounding continuity and do not form complete explanations. Do not crawl MDN as one uniformly licensed source. |
| Linux kernel docs | License markers vary by file; the kernel's documentation licensing guidance is file-specific. | No bulk acquisition; include only individually verified permissive files after rights review. |

For Go, PostgreSQL, and Rust, the single-license-per-document F3 record cannot silently encode a mixed-licensed page. A source adapter must either select documents whose included content has one verified license, omit separately licensed excerpts without damaging the retained explanation, or wait for an owner-approved schema/license treatment. Do not add Apache, MIT, BSD, or PostgreSQL license identifiers to the allowlist as part of this research.

OpenStax, Pressbooks, LibreTexts, OERCommons and public-domain LoC/GovInfo materials are sensible science/education discovery targets. The Common Pile paper specifically uses per-item CC/public-domain filters and sometimes validates license statements in document front/back matter. RiNA must still check individual page/document licenses, revisions, attribution, figures/quotes, assessment answers, and any use restrictions. No new license identifier is proposed as registered here.

## Research evidence relevant to data choices

| Work | Venue/date and method | Empirical result | Limitations and RiNA applicability |
|---|---|---|---|
| [DataComp-LM](https://proceedings.neurips.cc/paper_files/paper/2024/hash/19e4ea30dded58259665db375885e412-Abstract-Datasets_and_Benchmarks_Track.html) | NeurIPS 2024 Datasets and Benchmarks; controlled data curation testbed over Common Crawl, fixed training recipes, 53 evaluations, model scales 412M–7B. | Model-based filtering materially improved the DCLM baseline; the paper reports 7B results after 2.6T tokens. Small-scale rankings at 400M/1B correlated with 7B rankings in its tested set (Pearson r=.885/.919). | Its smallest model is ~74x larger than RiNA. Most dimensions were ablated individually, one tokenizer dominated, and run-to-run seed variation was not explored sufficiently. Use the experiment-design lesson (measure interventions under fixed model/training), not its filter score or mixture. |
| [FineWeb](https://proceedings.neurips.cc/paper_files/paper/2024/hash/370df50ccfdf8bde18f8f9c2d9151bda-Abstract-Datasets_and_Benchmarks_Track.html) | NeurIPS 2024 Datasets and Benchmarks; 15T tokens from 96 Common Crawl snapshots; extraction, heuristic filtering and MinHash ablations; FineWeb-Edu filtering experiments with 1.82B model / 28B–350B token runs. | Several extraction/filter/dedup choices improved measured downstream scores; FineWeb-Edu improved results on knowledge/reasoning benchmarks at those scales. | Web-only, far larger scale; web biases, toxic content, residual PII; released corpus ODC-By does not grant underlying page rights. Not evidence for dialogue or RiNA mixture ratios. |
| [The Common Pile v0.1](https://proceedings.neurips.cc/paper_files/paper/2025/hash/52acc050138d6f40dad6f12f91a4ce22-Abstract-Datasets_and_Benchmarks_Track.html) | NeurIPS 2025 Datasets and Benchmarks; 30-source 8TB pool; filtering, deduplication and reweighting; controlled 7B-model comparison and 1T/2T runs. | Demonstrated a broad openly licensed source mix can train competitive 7B models at the tested token budgets. | 7B scale is ~1,255x larger than RiNA, and 1–2T tokens is not comparable to a 15–40M-position pilot. The authors document licensing, residual third-party material, and source-quality caveats. Use as a source catalogue; audit each source independently. |
| [Scaling Data-Constrained Language Models](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9d89448b63ce1e2e8dc7af72c984c196-Abstract-Conference.html) | NeurIPS 2023; repeated-data/compute experiments across models up to 9B and budgets up to 900B tokens. | At fixed compute, up to four passes had negligible loss change versus unique tokens in their experiments; with more repetition, marginal value of more compute decayed. | The tested architectures and scales are unlike this 5.58M recurrent MoE. It supports tracking unique positions separately from epochs/repeats, but does not establish an optimal data target or repeat threshold for RiNA. |
| [Ubuntu Dialogue Corpus](https://aclanthology.org/W15-4640/) | SIGDIAL 2015; constructed dyadic threads from multi-party IRC logs and evaluated response selection. | Reported 930k human-human technical-support dialogues, 7.1M utterances, 100M words, mean 7.71 turns. | Initial questions can repeat across multiple extracted dyads; timestamps are not used to split hours/days; technical support is domain-skewed; original rights/privacy remain unresolved. |

These studies do not demonstrate that RiNA's generation issue is caused by its data mix. The testable corpus intervention is to add rights-cleared, source-faithful multi-turn dialogue and measure coverage/diversity and held-out language-model outcomes under the frozen tokenizer and unchanged training protocol.

## Composition and quality measurements to retain

The current F3-A byte/token shares above are the baseline. Its maximum single-source train byte share is 36.69% (Standard Ebooks), and the frozen snapshot report notes the 40% per-domain convention cap: narrative essays are 36.69% of bytes but 40.49% of pieces. F3-B's recorded *new-after-dedup* positions are 45.2% legal and 54.8% natural sciences; its new candidate bytes are 5,587,064 GovInfo and 5,622,642 PMC bytes. Thus the existing candidate increment does not repair the dialogue, education, or general-prose shortfalls. This is a measured candidate upper bound, not a recommended mix. Preserve the existing 40% concentration convention and calculate both bytes and frozen-tokenizer positions when a new snapshot can be built.

For any future conversation row, retain source-authentic boundaries and type `natural_dialogue`, `interview`, `educational_discussion`, `technical_conversation`, or `fictional_dialogue` separately. A row must include source/family identifiers, exact stable source URL/revision, author/speaker attribution basis, original license evidence, acquisition and extraction version, raw/extracted hashes, language, turn count, speaker count, review/admission status, and PII/quality flags. Keep the entire interview/thread/conversation family in one split. Never serialize a participant as an assistant or synthesize missing turns.

For each family and the aggregate, report bytes and frozen-tokenizer counts; actual unique supervised positions; length and turn distributions; source/domain concentration; exact/near-duplicate and benchmark-overlap counts; extraction integrity; vocabulary/round-trip coverage; lexical diversity/repeated n-grams; question/response, greeting, explanation, clarification, repair and multi-turn measures; natural vs fictional proportions; PII findings; and license/authorship distributions. Quality heuristics remain diagnostics, not evidence of factual accuracy.

## Deliverable state on this branch

| Deliverable | Current evidence |
|---|---|
| Source research and primary rights evidence | This report; candidates remain unregistered where applicable |
| New candidate rows/acquired licensed content | **0**; exact blockers: no active HF credential/cache, Hugging Face egress denied, US region/storage not established; OANC rights conflict and other new sources not registered |
| Genuine conversation measures | No newly acquired dialogue rows; OANC/NARA/NASA/Ubuntu source-level potential documented; no utterance-level counts measured |
| Cumulative positions | F3-A 6,659,600 admitted; existing F3-B 2,494,188 deduplicated candidate upper bound; B1 best-case 9,153,788 / 15,000,000 (61.0%), 5,846,212 short |
| Existing dedup/contamination | F3-B scalable audit against all F3-A splits: 406 duplicate/near-duplicate candidates, 714 novel. External benchmark references unavailable; no contamination claim |
| Rights/authorship inventory | Per-source evidence summarized above. New sources are proposed only; no rights or authorship decision fabricated |
| Human review/admission | Existing F3-A signed rules untouched. No new source decision log or admission rule is possible without registered/acquired rows and a real sample; no signature created |
| Frozen tokenizer | Existing F3-B candidates pass identity/coverage/round-trip checks. No measurement possible for not-yet-acquired sources |
| Private artifacts | Existing F3-B HF repository is documented in the repo, but not recoverable in this runtime. No new upload attempted |

## Exact continuation blockers

1. **Recover existing F3-B quarantine:** the environment has no `HF_TOKEN`/HF cache; Cloud Environment reports empty secret/runtime-variable bindings; the enforced outbound allowlist does not include Hugging Face; direct request to the private repository fails with HTTP 403 from the CONNECT tunnel. Need the promised HF credential binding and permitted Hugging Face egress, without exposing the token.
2. **US-only storage/processing:** this runtime status has no region/location field establishing US residency. Need an approved US-resident processing and private-storage path before new licensed text is downloaded, processed, or uploaded.
3. **OANC:** source maintainer/rightsholder clarification of the current OANC page versus bundled EULA, including the exact dataset components, commercial research use, model training, and downstream model/distribution rights. Then owner source registration and license id approval.
4. **NARA/NASA PDFs:** explicit project approval for a PDF ingestion path/dependency and its extraction/version/integrity gates; no PDF library added here.
5. **Ubuntu IRC:** obtain authoritative license/consent from log operator and source contributors or exclude it. Existing paper/wiki statements are insufficient in light of the contradictory original-record evidence.
6. **Owner registration:** any other new source and license identifier requires the existing owner source-registration step. Proposed sources in this report are not active registry entries.

