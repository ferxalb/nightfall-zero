# Rule for showing best and worst generations (declared 2026-12-04, before generations.json was complete or read)

Source: `generations.json` (`scripts/rina_demo.py`). Every output is kept in that file; nothing is filtered or regenerated.

1. **Validation prompts (12: 3 per domain, chosen by the fixed `f3_eval` hash rule).** Ranked by the selected checkpoint's greedy
   token agreement with the true 64-token continuation; ties are broken by `document_id`. Shown: the 2 highest and the 2 lowest,
   verbatim, with the reference continuation and the same prompt's best-F3-A greedy output.
2. **Open prompts (8, hand-written evaluation inputs, never training data).** All 8 are shown, using the selected checkpoint's
   sampled seed-1 output (T 0.8, top-p 0.95). There are no references, so no ranking.
3. **Aggregates over every item:** mean agreement, distinct-bigram fraction, maximum identical-token run, and determinism
   (every run repeated once), for both checkpoints.

`scripts/rina_samples.py` applies this rule mechanically and writes `SAMPLES.md`.

**Storage amendment (2026-12-04, after generation, before reading the results; the selection rule is unchanged):**
- `generations.json` holds validation prompts and continuations, which are corpus text. It lives in
  `data/f3/first-intelligence/` (gitignored), with `SAMPLES-full.md` next to it.
- The Git copy `SAMPLES.md` replaces those strings with sha256 prefixes and metrics, as the `git_safe` precedent in
  `infra/modal/f3eval.py` does.
- Open prompts and their outputs are not corpus-derived, so they are shown in full.
- `max_identical_token_run` misses period-2 loops ("and, and, and" scores 1); distinct-bigram fraction catches them.
