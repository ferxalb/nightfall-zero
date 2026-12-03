# Corpus expansion plan for general-language pretraining (plan only — nothing here is acquired, admitted or authorized)

Status: approved corpus size is **0**; the frozen snapshot `711252cc…` (GovInfo BILLS-118 pilot, 181 train / 8 validation documents, 372,047 supervised target positions per train epoch) is
suitable only for pipeline validation and bounded legal-text learning. F2-RS01 evidence for why expansion, not router tuning, is next: after 100 updates all neural arms (5.75–6.00 nats) are worse than a
train-fitted smoothed bigram (5.19), 29.9 % of validation bigrams are unseen in training, and 100 updates make ~8.8 passes over 372k positions (88 % repeated exposure).

## Hard constraints carried over
No synthetic or LLM-generated text; unknown provenance/rights/authorship ⇒ quarantine; acquisition never approves; only a human `ReviewDecision` plus a frozen, verified snapshot admits data; training reads only
`rina.data.snapshots.load_snapshot`; validation/test families are never moved into train; no paywall/robots/rate-limit circumvention; no pretrained weights or distillation; no corpus expansion inside a controlled experiment.

## Target composition (proposal)
- At least 3 independently authored source families and 3 prose domains, with held-out FAMILIES (not just documents) for validation and test in each domain.
- Candidate families already assessed in `research/f2/READINESS.md`: GovInfo BILLS (legal, existing frame; per-document third-party-copyright caution), versioned Python docs (technical/instructional;
  PSF terms and notices), PMC permissive open-access subset (scientific; per-article CC0/CC BY evidence, approved services only), public-domain literary works (narrative; **blocked** until jurisdiction-specific
  rights evidence is available). Wikipedia remains deferred by existing direction. Additional families need human registration with terms and robots read.
- Scale ladder (proposed gates, not measured promises): stage A ≈ 10× current train positions (~4M) to test whether bigram-beating appears; stage B ≈ 100× (~40M); stage C only after A/B evidence and a separate budget.
  Each stage is a new frozen snapshot, a new tokenizer fitted on its train split only, and a new pre-registered run — never an in-place change.

## Required engineering before any acquisition at scale
1. Replace the bounded reference loader (it refuses > 5000 documents and does brute-force near-duplicate pairs) with an audited scalable scan (MinHash/LSH with recorded thresholds), keeping family-aware splits and the fail-closed admission rules.
2. Contamination index with real benchmark references; PII and language-ID upgrades (current: regex PII, stopword language heuristic).
3. Per-family review sampling (ADR-0006): stratified human review sample with zero rights/authorship failures before a family rule is signed; owner signs rules.
4. Tokenizer refit (train split only), exact round-trip and byte-attribution gates re-run; baselines (unigram, smoothed bigram, trigram) recomputed per snapshot as the standing reference for absolute CE/bpb.

## Gates and evidence required (each needs owner decision)
G-A register sources (terms + robots) → G-B acquire into write-once raw/quarantine → G-C extract/quality/dedup/families/contamination → G-D human review + signed family rule → G-E freeze + independent verification →
G-F tokenizer → G-G pre-registered baselines + ≥3 paired seeds, owner-authorized plan with cost ceiling (A100-80GB only for GPU work). H1–H3 remain untested until a dedicated plastic/consolidation schedule exists.

## Cost and risk notes
Acquisition, extraction and baselines are CPU work (no GPU). Training cost scales with tokens; the F1 reference measured ≈ 300k tokens/s core throughput (A100-80GB, FP32, B64×T512), i.e. one pass over 40M tokens ≈ 2–3 minutes of pure step time — an estimate to be re-measured, not a budget.
Main risks: rights/authorship uncertainty (quarantine rate), domain skew toward the legal pilot, and validation leakage via mirrors/editions (family splits).
