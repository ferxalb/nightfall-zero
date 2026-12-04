# ADR-0011: F5 Elastic Core — residual width decoupled from compute width (before any run)

Date 2026-12-04. Status: proposed. Nothing is trained or authorized.
Design: `research/f5/DESIGN.md`. Pre-registration: `research/f5/f5-preregistration.md`.

1. **Mechanism.** Adopt Hierarchical Residuals (arXiv:2610.41711) as a prototype (`src/rina/architecture/elastic.py`), with one RiNA loop per block (B = loops).
   - Kept unchanged: Gated DeltaNet, top-1 MoE, plastic rank, function-preserving growth, ExpertPlan and the tied head.
   - `Foundation` itself is not changed.
2. **RiNA-specific adaptation A1 (entry norm).** Because the loops share weights, every loop must read a state at the same scale. The paper-faithful variant is kept as a control.
3. **Measured constraints that shape the experiment.**
   - The interfaces are not amortised at this scale: EC-256/512 costs +21.7% forward FLOPs.
   - The LM head is 58% of F1's FLOPs.
   - The outer state's reachable dimension is ≤ (loops+1)·d, so UT-128/384 is the rank-matched control of UT-128/512.
   - Comparisons are at matched training compute, never at matched steps or parameters.
4. **Data.**
   - F5 trains from scratch, one pass, on the first frozen corpus release after v1 (gate D1).
   - Repeated F3-A exposures are not new knowledge.
5. **Not introduced.** Subquadratic memory and adaptive halting.
6. **Budget.** F5 has its own budget, separate from the closed H1 → F4 campaign: proposed USD 5.00 for A0 + A, 4.00 for B and 9.00 cumulative, each phase with its own authorization.
