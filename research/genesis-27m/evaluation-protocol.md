# Genesis 27M independent capability evaluation

The current base checkpoint already has the v0 quantitative suite in
`rina.inference.capability`, the protected usable-v0 thresholds in
`research/first-intelligence/DECISION.md`, and the unseen-document/context
evaluation in `scripts/rina_final_eval.py`. Preserve all three.

This extension adds a private, separately authored human-language suite. The
suite file lives outside Git (the ignored `data/evaluation/` tree is a storage
location, not a training source) and is never mounted into training or tokenizer
jobs. Record its SHA256 and seal date before evaluating any Genesis checkpoint.
Have two raters score pseudonymous responses independently, with a third review
for disagreements larger than one point. A person who has seen the checkpoint
identities must not rate the blinded file.

Use the same tokenizer model bytes and deterministic decoding settings for the
base Stage-A, post-dialogue Stage-B, and post-instruction Stage-C checkpoints.
Each checkpoint is loaded with its own tokenizer manifest and training snapshot
binding; the evaluator checks that all three model files have the same digest. The
runner `scripts/rina_genesis27m_eval.py` emits shuffled model labels and a
separate private key file. Keep the key from raters until scoring is locked.
`rina_genesis27m_eval.py` refuses eval files under the Git checkout, binds the
holdout digest, verifies checkpoint hashes, checks that weights remain
unchanged, and executes generated Python only through the existing isolated
code sandbox.

For every capability, author at least 10 easy, 10 medium, and 10 hard prompts.
The suite schema has one item per prompt, an explicit difficulty 1–3, and a
rubric. This yields at least 30 items per capability for stable estimates.
Include both ordinary English and educational/conversational registers. No test
item or answer key may be copied into the training corpus.

| Capability | Probe | Primary score |
| --- | --- | --- |
| Grammatical competence | Minimal pairs with a context and grammatical vs. ungrammatical continuation | Pair preference plus blinded human acceptability rating |
| Meaningful sentence continuation | Open-ended continuation from authored prefixes | Human relevance, grammar, coherence, and repetition rating |
| Direct question answering | Short factual or definitional questions with sealed reference rubric | Human correctness, directness, and abstention score |
| Basic conversation | Multi-turn everyday conversations without hidden tools | Human relevance, turn-taking, and coherence rating |
| Instruction following | Format, length, ordering, and multi-constraint requests | Constraint checklist and usefulness rating |
| Context-grounded response | Supplied passage with questions requiring only passage facts | Answer support, citation-to-passage, and unsupported-claim rate |
| Factual consistency | Multiple questions about stable facts and paired consistency probes | Correctness and contradiction rate |
| Simple logic | Small premise/relation problems, including negation and ordering | Exact answer accuracy and explanation validity |
| Executable programming | Human-authored function requests with tests | Greedy pass@1 and sampled pass@10 in the existing networkless sandbox |
| Multi-turn retention | Fact introduced, intervening conversation, later recall question | Exact fact retention and correct speaker attribution |

Report per-capability scores by difficulty, overall means, 95% intervals where
appropriate, inter-rater agreement, and paired checkpoint differences. Do not
collapse the suite to one score: a gain in instruction following must not hide a
regression in grammar, grounded factuality, or retention. Report actual outputs
and a short qualitative error analysis from the blinded set.

The existing `knowledge.json`, `code_tasks.json`, domain validation bits/byte,
trigram baselines, context-use probes, generation diversity checks, and
first-intelligence usable-v0 thresholds remain mandatory regression results.
Next-token loss is reported alongside these measures, never as a proxy for
interactive usefulness.

## Blinded rating and unblinding procedure

The model runner writes a private result JSON and a separate `.key.json` file.
Give raters only the result JSON. Each primary rater submits a private JSON file
with this shape; ratings use the item's rubric and an ordinal score from 1
(incorrect or unusable) to 5 (correct and useful):

```json
{
  "schema": "rina-genesis27m-ratings-v1",
  "suite_sha256": "<sealed suite digest>",
  "results_sha256": "<blinded result file digest>",
  "rater_id": "rater-a",
  "rater_role": "primary",
  "ratings": [
    {"model_label": "model-1", "item_id": "opaque-item-id", "score": 4}
  ]
}
```

Both primary raters score every output. If their scores differ by more than one
point, a third, blinded adjudicator rates only those disputed outputs. The
scorer refuses to lock results until every such disagreement has a third score.
Checkpoint and weight digests stay in the separate key, so raters do not receive
model fingerprints before the score report is locked.
It reports per-capability and per-difficulty means with item-bootstrap 95%
intervals and quadratic weighted kappa between the primary raters. It also
reports the automated grammar pair-preference rate and programming greedy
pass@1 / sampled pass@10 rates by difficulty. It never reads the key while
computing blinded scores.

Keep the runner result, rating files, score reports, and key outside the Git
checkout. Score first, retain the digest of the resulting locked report, and
only then unblind paired Stage-A/B/C differences:

```sh
uv run --frozen --python 3.11 --extra dev python scripts/rina_genesis27m_eval_scores.py score \
  --results /private/genesis/blinded-results.json \
  --ratings /private/genesis/rater-a.json \
  --ratings /private/genesis/rater-b.json \
  --out /private/genesis/blinded-scores.json
uv run --frozen --python 3.11 --extra dev python scripts/rina_genesis27m_eval_scores.py unblind \
  --blinded-score /private/genesis/blinded-scores.json \
  --blinded-score-sha256 <locked-score-sha256> \
  --key /private/genesis/blinded-results.json.key.json \
  --out /private/genesis/unblinded-comparisons.json
```

## Sealed-suite record schema

The private JSON has this top-level shape:

```json
{
  "schema": "rina-genesis27m-independent-v1",
  "corpus_eligible": false,
  "authorship": "human author / reviewer",
  "sealed_on": "YYYY-MM-DD",
  "items": [
    {
      "id": "opaque-item-id",
      "capability": "direct_qa",
      "difficulty": 1,
      "turns": [{"role": "user", "text": "..."}],
      "rubric": "..."
    }
  ]
}
```

For `grammar`, use `prefix`, `preferred`, and `alternative`. For
`sentence_continuation`, use `prompt`. For `executable_programming`, use
`prompt` and `tests`. Every other category supplies one or more `turns`; the
multi-turn retention group requires at least two turns. Context questions may
also store a `context` and sealed `expected_answer`; context is provided to the
model in a system turn. The expected
answer stays with the private suite and is not included in the public campaign
documents.
