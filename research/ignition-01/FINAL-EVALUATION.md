# IGNITION-01 final evaluation

Use v1 validation for training decisions and checkpoint selection. The published 55-item knowledge and
30-task Python suite remains a historical development comparison. Its cross-document and within-document
coherence accuracies already sit between 0.97 and 0.98. Use those accuracies as regression floors.

A custodian seals a separate JSON file before any final scoring. Keep the bytes outside the repository and
give training operators only the pre-registered SHA-256. Check independent documents and benchmark items
against the approved train and validation inventories for duplicates and contamination. Keep the provenance and
contamination review with the sealed input. Freeze the chosen before and after checkpoint hashes before running
the final evaluation. Final results cannot influence a rerun, checkpoint choice, training stop, or tuning.

The holdout file has `schema` equal to `nz-ignition-final-v1` and consists of three lists.

| List | Required fields |
| --- | --- |
| `knowledge` | `domain`, `prefix`, four distinct `options`, and zero-based `answer` |
| `code` | `name`, a Python function `prompt`, and executable `tests` including assertions |
| `documents` | unique `id`, `domain`, and `text` with at least 240 frozen-tokenizer tokens |

Run the evaluator using the frozen tokenizer and the authorized checkpoint files. Code execution requires
Linux Bubblewrap with private namespaces, system Python, and `prlimit`. The command fails if sandbox setup
fails.

```bash
python scripts/rina_final_eval.py \
  --holdout /private/final.json --holdout-sha256 "$HOLDOUT_SHA256" \
  --before /private/before.pt "$BEFORE_SHA256" --after /private/after.pt "$AFTER_SHA256" \
  --tokenizer /private/v1-tokenizer --tokenizer-snapshot "$V1_SNAPSHOT_ID" \
  --out /private/ignition-final-results.json
```

The private result contains all greedy document continuations, greedy Python completions, ten seeded Python
samples per task, and exact pass/fail results. Report point estimates, denominators, and domain results. The
document comparison scores the same 48 targets after a prefix of 32 or 192 tokens, reports bits per byte by
domain, and records the reference continuation. Assess coherence and factual consistency against the references
on the full fixed sample under blinded checkpoint labels before reporting. Keep corpus text, private test
items, reference continuations, and other unpublished material outside public artifacts. Archive the full result
privately.
