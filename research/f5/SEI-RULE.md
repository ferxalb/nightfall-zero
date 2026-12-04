# F5 SEI — rank selection rule (written 2026-12-04 BEFORE running `research/f5/sei_eval.py`)

Shape: UT-128/384 (d = 128, D = 384, B = 2), block projection, low-rank correction, r in {16, 32, 64}.

Measured on CPU with test-only random token ids, 3 init seeds, no training:

- A(r): mean over the 2(B+1) interfaces and 3 seeds of the cosine between the dense-HiRes gradient G of each effective interface
  matrix and the first-order change the SEI parametrisation makes under one Adam-free step with the structure-aware LR multipliers
  (dM = J K J^T G). It is measured at the perturbed point (U ~ N(0, 1/r), V as initialised). At init U = 0, so the tangent is degenerate.
- F(r): SEI interface forward FLOPs per token / dense HiRes interface forward FLOPs per token (analytic, verified by FlopCounterMode).

**r\*** is the smallest r with A(r) >= 0.9 * A(64) and F(r) <= 0.5. If no r qualifies, r\* = 32 is recorded as a default and the
selection is flagged "rule not met".

Stability gate, for every r: all measured values are finite, and the outer state's per-loop input RMS is within 2x of dense HiRes.

This is a structural proxy at initialisation. It does not predict loss. r\* fixes only the single SEI arm of phase A, and no other
rank is trained in phase A.
