# Genesis 27M Stage A (B64 optimized stack) — 2026-12-05

Tag `genesis27m-stage-a-b64-20261205` (Modal volume `nz-genesis27m`, dir `genesis27m-stage-a-b64-20261205/A/`, 34 step checkpoints + `checkpoint.pt`, append-only).
Config `configs/fi/genesis-27m-stage-a-b64.json`; snapshot `217e858e…` (v1+A1), tokenizer `tokenizer-bpe8192-a1`; seed 20261204.
Authorization: session-scope owner instruction (CLAUDE.md 2026-12-05 scope; chat). Not an owner-signed document; see `authorization.json`.

## Preconditions (A100-80GB, all run, evidence in sibling dirs)
- `validate-20261205`: triton_wy vs FP64 reference y 1.7e-7, grads 2.6e-7 (incl. reset/padding); expert + loss parity ok; 256 unit tests passed.
- `parity-p1-20261205`: 200 real-data steps, val bpb FP32 2.2353 vs candidate 2.2382 (+0.13%): PASS.

## Result
- Stop: `epoch_limit`, 1208 steps, 4 epochs, 39,460,028 supervised tokens. 26,727,060 params.
- Best = final checkpoint `step-001208.pt` sha256 `97eccede9cf333c9d19e3d8bb84095087da7dcba54d3c944086016e5b405834e` (stored locally in gitignored `artifacts/`; NOT in Git; NOT yet published to the HF checkpoint repo).
- Validation bits/byte: 3.417 -> **1.7457**; still improving at the end. Final train CE (last 50 mean): 4.516 nats/token.
- Throughput actually measured in this run: train-loop **239,638 tok/s**, end-to-end (incl. validation, 25 checkpoints, compile) **121,882 tok/s** over 324 s. The 645,880 tok/s bench figure was a synthetic steady-state step; it was not reached end-to-end.
- Peak CUDA memory 4.23 GiB.

## Generations (`generations.git-safe.json`; raw with corpus text only in gitignored `artifacts/`)
Not meaningful yet: greedy decoding degenerates into repetition loops (", and, and, and"), mean greedy agreement with the true continuation 0.012;
sampled text (T 0.8, top-p 0.95) is locally English-like with domain-style fragments but incoherent. No functional capability is claimed.

## Validation curve (bits/byte)
| step | val bpb |
|---|---|
| 0 | 3.4168 |
| 50 | 2.8407 |
| 100 | 2.5381 |
| 150 | 2.3659 |
| 200 | 2.2330 |
| 250 | 2.1791 |
| 300 | 2.0849 |
| 350 | 2.0222 |
| 400 | 2.0049 |
| 450 | 1.9718 |
| 500 | 1.9353 |
| 550 | 1.9359 |
| 600 | 1.8877 |
| 650 | 1.8653 |
| 700 | 1.8483 |
| 750 | 1.8432 |
| 800 | 1.8222 |
| 850 | 1.7990 |
| 900 | 1.7845 |
| 950 | 1.7797 |
| 1000 | 1.7686 |
| 1050 | 1.7621 |
| 1100 | 1.7572 |
| 1150 | 1.7509 |
| 1200 | 1.7475 |
| 1208 | 1.7457 |

## Cost
Provider-billed cumulative for 2026-12-05/06 across all apps: $3.7775 (billing report, lags slightly) of the $10.00 cap.
