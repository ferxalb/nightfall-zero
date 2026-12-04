# RiNA Genesis: readiness for the next substantive learning phase (2026-12-04)

Nothing here launches an experiment or spends money. Every paid job needs its own owner-signed authorization (`infra/modal/plan.py::require_authorization`; A100-80GB for GPU, CPU work never gets a GPU).

## Carried in from the closed H1 series (ADR-0008)
- Depth-1 function-preserving expert branching, `set_child_only` / `set_plastic_only` localized adaptation, optional `grow_rank`. Recursion is opt-in (`allow_recursion=True`) and experimental.
- Use localized adaptation as the retention-safe mode, not as the way to learn a lot: measured learning is 6-8% of full-weight learning. A learning phase that must actually acquire knowledge needs full-weight or much larger trainable capacity, and then forgetting must be measured and budgeted (H1: F/L 1.3-3.2 for full-weight adaptation).
- Defaults for any branching run: share 0.5, gate calibrated on TRAIN tokens only, original tensors frozen and checked bit-identical, function preservation (max |logit delta|) recorded at every branching.

## Known gaps to close before or during the next phase (no experiment needed for the first three)
1. **CLOSED on CPU by F4-01 (`rina.architecture.topology`, `tests/unit/test_topology.py`).** Was: branch tables are not in `state_dict`: a checkpoint of a branched model would lose the gate. Save `branch_child/branch_dir/branch_bias` (and the grown router/expert rows, offsets) explicitly in the checkpoint and `integrity.json`, and add a round-trip test, before storing any branched checkpoint in the history repo.
2. **Partly answered** (`research/f4/validation.md`: the listed torch tests, incl. the two once-flaky ones, pass on CPU here under torch 2.2.2 + an RMSNorm shim; still not run on the pinned torch/Linux). Was: torch tests cannot run on the owner's Intel Mac and CI is no longer used. Run `pytest tests/unit/test_cell.py tests/unit/test_foundation.py tests/unit/test_branch.py tests/unit/test_growth.py tests/unit/test_h1.py tests/unit/test_h1b.py` on Linux/arm64 (or an authorized Modal CPU job) and record the outcome. Two older tests (`test_growth` exact inertness, `test_h1` end-to-end) were seen failing on some runners at the commit before H1c; they are unexplained and not fixed.
3. The H1c code changes made after the signed run (`allow_recursion` guard) are untested on torch; the signed H1c digests are verified against git history, not the working tree (`tests/unit/test_h1_history.py`).
4. Open owner decisions from `research/architecture.md` §8: O1 procedural test-bench streams (never in a corpus), O2 vocabulary 8192 re-decision once a tokenizer can be fitted on the approved train split, O3 authorization.
5. Open research questions the data cannot answer yet (not scheduled): gate design, child share, number of branched experts, domains beyond `programming`, repeated phases (H3 has no consolidation mechanism). Any such experiment needs pre-registered thresholds, >=3 paired seeds and a new authorization.

## Data and checkpoints (durable rules from CLAUDE.md)
- Corpus: the permanent home is the private HF dataset `ferxalb/nightfall-zero-corpus` (US rights scope); use release versions and snapshot IDs, treat F3-A/F3-B as historical labels, keep candidates awaiting technical admission outside training splits, restore with `python scripts/f3_hf.py pull`. Policy: `research/data-policy.md`, `research/f3/DATASET-HF.md`. Training reads only `rina.data.snapshots.load_snapshot`; approved corpus size is whatever the verified snapshot says, never assumed here. No synthetic training data; no pretrained weights.
- Checkpoints: append-only private repo `ferxalb/nightfall-zero-checkpoints`, one new path and tag per experiment version, sha256 bound to snapshot id, tokenizer hash, config and seed; historical checkpoints listed in `protected.json` and verified unchanged before/after each run. The existing F3-A checkpoints used by H1-H1c were unchanged in every job.

## Checklist for the first learning-phase run (all must be true before authorization is requested)
- [ ] Snapshot id/release chosen and verified (`python -m rina.data.cli verify-snapshot`), tokenizer hash recorded.
- [ ] Gap 1 closed (branch state persisted) if branching is used; gaps 2-3 run on Linux/arm64 with results recorded.
- [ ] Hypothesis, metric, thresholds and seeds pre-registered; controls named; cost plan printed (`budget_report`) with worst case under the proposed limit.
- [ ] Owner-signed authorization written in `research/<run>/authorization.json`, bound to plan digest and source digests.


## Update 2026-12-04: F4-01 executed
See `research/f4/analysis.md` and ADR-0009. Topology persistence is adopted; the utility subrouter stays experimental; global replay was the strongest control. Checkpoints of the 21 F4-01 arms are in volume `nz-h1` (`rina-f4-01-20261204`), not yet published to the HF checkpoint repo.
