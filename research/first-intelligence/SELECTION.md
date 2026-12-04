# Checkpoint selection rule (declared 2026-12-04, before any selection metric was computed)

Candidates: every checkpoint in the private hub store `ferxalb/nightfall-zero-checkpoints` at commit `49f24859`
(3 F3-A pretraining seeds, 21 F4-01 adapted checkpoints), each re-hashed against its `integrity.json` and the hub's LFS sha256
(`scripts/rina_checkpoints.py pull`). The 12 F4-02 checkpoints are on Modal volume `nz-h1` and not reachable from a session:
they enter only after their authorized publication.

Data: frozen snapshot `1c148df3…` VALIDATION split only, packed exactly as F3-A packs it (`pack(validation, tok, 512)`),
metric `evaluate_f3` (sum NLL / supervised targets; bits/byte over target UTF-8 bytes). The TEST split is never read.

Rule:
1. Primary: lowest overall validation bits/byte.
2. A candidate counts as better than the best F3-A seed only if it is lower by more than the F3-A between-seed range
   (max − min of the three seeds); otherwise the best F3-A seed is chosen (a pretrained base is simpler and its whole
   history is on record).
3. Reported for every candidate, not used for choice: per-domain bits/byte, CE, router load.
4. Reproducibility check: the CPU re-evaluation of each F3-A checkpoint must match the bits/byte recorded by its A100 run at
   step 1000 (`research/f3a/results/<arm>/summary.json`) within 1e-3 bits/byte, or the selection is void.

Script: `scripts/rina_select.py`. Output: `research/first-intelligence/selection.json`.
