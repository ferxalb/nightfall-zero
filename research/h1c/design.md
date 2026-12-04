# H1c: recursive expert branching (design; NOT yet run on GPU)

Status: implemented and CI-validated on test-only tensors only. No Modal job has run; `authorization.json` does not exist (owner signature required).

## Mechanism
- Router untouched: rows, probabilities and output weight `p_max` are the original ones; the child has router offset -inf.
- A branched expert splits its own traffic with a fixed hard gate `z . dir + bias > 0` (random unit `dir`, bias set on adaptation TRAIN tokens so the child gets 50%). Child = exact clone, so the function is preserved by construction (measured max |logit delta| is recorded at every branching).
- Recursion: a child can be branched again (chain depth 3 in one arm). Only the newest leaf trains; parents, earlier children, router, memory, embeddings stay frozen (checked bit-for-bit: `frozen_unchanged`).
- Balance loss stays on the router's own choice; the reported load is the executed (post-branch) load.

## Question and arms (3 seeds, same checkpoints/batch stream as H1; controls read from H1 evidence, not re-run)
Does child-only training lower forgetting per unit of learning (F/L: plastic control 2.31, H1b arms 2.17-2.81)?
child_plastic_d1 (lr 1e-3, 450 upd), child_full_d1 (lr 1e-4 and 3e-4, 300 upd), child_full_d3 (lr 3e-4, branches at 0/100/200). 2 busiest experts branched. No pass/fail thresholds registered.

## Bounded Modal cost (computed by `infra/modal/h1c_plan.py::budget_report`, A100-80GB, region us, no retries)
Per seed: expected USD 0.323 (300 s estimate, not measured), worst case 0.596 (600 s timeout). Three seeds: expected 0.969, worst 1.787 <= H1c limit 2.00. Prior spend about 0.95 (H1 0.62 + H1b 0.33), so cumulative worst case ~2.74 <= 4.50.
Launch needs a signed `research/h1c/authorization.json` (`require_approval`); H1b's cannot be reused (action/plan/source digests differ).

## Validation actually run (earlier, on a GitHub Actions CPU runner, test-only tensors; CI is no longer used and its workflow was removed. Local Mac has no torch>=2.5, so torch tests are NOT re-run locally)
- `tests/unit/test_branch.py`: 8 passed (run twice). Function preservation (max |logit delta| < 1e-5 on 4 batches after each of 3 chained branchings) on the `loop`, `loop_fused` and `grouped` backends; router rows bit-identical; every token computed by exactly one expert; share of the child within 1 token of 50%; child-only training leaves every original tensor bit-identical; plastic-only child trains only plastic paths; plan worst case <= limit. The 1e-5 tolerance is not a bit-exactness claim: the row subsets differ between a parent and a child.
- ruff check/format clean on the new files. Plan bounds printed by the workflow.
- Pre-existing, NOT caused by H1c: `tests/unit/test_growth.py::test_grown_experts_are_exactly_inert...` and `tests/unit/test_h1.py::test_run_seed_end_to_end_on_fake_data` (bit-exact comparisons) pass on some runners and fail on others. Commit 950dc36 (before any H1c change) failed the same two in 3 of 3 control runs. Not fixed here.
- `tests/unit/test_h1b.py` historical check is now stricter: each signed H1b digest must equal the file in git at the authorization commit (verified locally: 6/6 match), and `require_approval` must refuse the current tree.
- Not run: any GPU job, any real-data result. No claim about stability-plasticity is made yet.
