# Genesis generation diagnostic: reproducible nucleus sampling (DRAFT, UNSIGNED, NOT AUTHORIZED, not run)

Supplements, never replaces, the greedy results of `research/f3b/eval-results/` (degenerate repetition, kept as is). To be run inside the **next authorized GPU session**; it is evaluation only, no training, no weight change, nothing written to any corpus path. Code: `src/rina/training/f3_sampling.py` (3 CPU tests on a tiny model with test-only tensors: `tests/unit/test_f3_sampling.py`; the CUDA path is untested).

## Configuration (proposed, owner may change before signing)
* Same three F3-A final checkpoints (weights hash checked as in G-a/G-b of `eval-protocol.md`) and the **same 12 prompts** (`f3_eval.generation_prompts`: 3 validation documents per domain, first 32 tokens), same pad/unk ban, same incremental decoding with the recurrent state.
* Nucleus sampling: **temperature 0.8, top-p 0.95**, **no repetition penalty** (no frequency/presence/no-repeat-n-gram constraint; any penalty is a later, separately registered arm). Probabilities are computed in float64 on the CPU from the model logits; the most probable token is always kept.
* **Fixed seeds** 20261301–20261305; sampler seed per (seed, document) = first 60 bits of `sha256("f3-genesis-sampling-v1:<seed>:<document_id>")`. 12 prompts × 5 seeds × 3 checkpoints = 180 samples of **128 new tokens**; the first 64 tokens are directly comparable with the greedy study. Every (prompt, seed) is generated twice and must be identical (reproducibility gate; failure is reported, not hidden). The greedy outputs are re-listed beside the sampled ones for the human sheet.

## Automatic measures (all reported per sample; per-domain means are only a summary)
distinct-1/2/3 fraction, repeated-4-gram fraction, maximum identical-token run, mean per-token log-probability under the untruncated T = 1 model, token agreement with the validation continuation (first 64, as in greedy), and per-prompt cross-seed diversity (fraction of 4-grams seen in exactly one seed, mean pairwise common prefix). No automatic measure is called "coherence".

## Human assessment (the only coherence evidence)
`rating_sheet` builds a blinded sheet from all greedy and all sampled continuations (greedy: 36 items, sampled: 180) in a seeded shuffle (seed 20261310) with opaque ids; the key (checkpoint, mode, seed, document) is stored separately and not shown to raters. Rubric, integer 1–5 on the continuation only: fluency, local coherence, topical consistency with the prompt, repetition (5 = none), plus a free-text note. At least two raters should rate independently; inter-rater agreement is reported; no rater sees which checkpoint or mode produced an item. Raters are people, not language models; no model-generated rating enters the report. Ratings are not claimed to measure factuality or reasoning.

## Preservation and non-use
Every output (prompts, token ids, text, metrics, hashes) is saved, never filtered by quality. Per the existing `git_safe` rule, text and token ids stay on the private `nz-eval` volume (corpus-derived prompt text must not be committed); Git receives metrics, hashes and counts only. All items carry `corpus_eligible: false`; generated text must never enter a corpus, snapshot, tokenizer fit or training batch (`CLAUDE.md` hard rule).

## Cost and authorization
Inference only, 60 samples × 2 runs × 128 tokens = 15,360 decode steps per checkpoint at batch 1; no estimate is registered until measured (the greedy study's decode stage was a small part of the 480 s planned job). A cost cap and plan digest are produced when the owner asks for the GPU session; it adds no new credential, dependency or infrastructure beyond one extra stage of the existing evaluation job.

## Integration into the next GPU session (2026-12-05)
Implemented as the `sampling` job of `infra/modal/f3b1.py` (plan `f3b1_plan.SAMPLING`, authorization action `f3b1-continuation`, same bounded A100-80GB session family as the continuation training): the registered configuration above is run on the three F3-A checkpoints **and** on the three C-mix continuation checkpoints, with the greedy study re-run on each, a blinded rating sheet (`rating-sheet.json`) and a separate key (`rating-key.json`) on the private volume `nz-f3b1`. Cost: estimated USD 1.24 / maximum USD 2.06 for that job (the duration, 1,200 s, is an estimate; no measurement exists).
