# ADR-0008: Adaptation mechanisms in RiNA Genesis after the H1 series

Date 2026-12-04. Status: accepted by the owner's closing instruction. Evidence: `research/h1/SERIES-CLOSURE.md` (H1, H1b, H1c; 3 seeds, one domain, F3-A checkpoints).

Decision:
1. **Adopt** function-preserving expert branching at depth 1 (`rina.architecture.growth.branch_expert`): the router and its probabilities are untouched; the child is an exact clone taking a fixed share of the parent's traffic through a hard gate; exactness is measured, not assumed (max logit delta 0.0 in 12 runs).
2. **Adopt** localized adaptation as the retention-safe mode: train only the new child (`set_child_only`, full-weight child preferred over plastic-only child) and/or the plastic paths (`set_plastic_only`). It is protective and learns little; it is not the learning engine.
3. **Adopt as optional** rank growth (`grow_rank`): more plastic learning, no demonstrated stability benefit.
4. **Keep experimental**: recursive branching (child of a child). `branch_expert` refuses it unless `allow_recursion=True`. H1c measured depth 3 worse than depth 1.
5. **Reject for Genesis defaults**: activating untrained clones by router-row splitting (H1b), and unconstrained full-weight adaptation on domains to be retained (H1).
6. The foundation forward is unchanged when no branch exists (`branch_child is None`); all F1 equivalence evidence remains valid. Branch tables are plain attributes, not buffers, so checkpoints are unaffected; they are not saved in checkpoints yet (see next-phase doc).

Consequences: no claim of continual-learning benefit is made; every adoption is conditional on the limitations listed in the closure document. Any further experiment needs a new owner authorization and pre-registered thresholds. The H1b/H1c signed digests are checked against git history (`tests/unit/test_h1_history.py`), so later source edits do not invalidate or hide the historical evidence.
