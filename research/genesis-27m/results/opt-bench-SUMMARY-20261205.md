# Genesis 27M optimization bench — preserved evidence (2026-12-05)

Throughput exploration is **stopped**. Raw evidence: `opt-bench-r1|r2|r3-20261205/` (arms.jsonl, meta.json, summary.json).

## Selected initial training candidate (r3, A100-SXM4-80GB, torch 2.15.0+cu132, triton 3.9.0)

`bf16_sel` + `temporal_backend=triton_wy` + `expert_backend=grouped_mm` + `loss_backend=liger` + fused AdamW + `torch.compile(mode=default)`, batch 64, seq 512:

- 645,880 supervised tok/s (647,144 total), median step 50.63 ms, peak alloc 3.83 GiB, finite, compile 28.2 s.
- Same stack without compile: 308,642 tok/s. chunk_wy + compile: 590,141. reduce-overhead: 513,445 (slower; not used).
- Batch > 64 gave more tok/s (B256 739K) but is not adopted: fewer optimizer updates on a ~39.5M-token budget hurt learning efficiency.
- r3 arm `last_ce` values are throughput-bench numbers on test tensors, not quality evidence.

## Schedule adaptation (configs/fi/genesis-27m-stage-a-b64-candidate.json)

Budget (stage-a-a1-budget.json): 4 epochs x 19,308 windows (39,542,784 positions). B16 -> 4828 steps; B64 -> 302 steps/epoch x 4 = 1208 steps.
Warmup 60 (~5%, same fraction as 250/4828), cosine to 0.1x at step 1208, peak lr 4e-4 -> 6e-4 (< sqrt scaling for 4x batch, conservative), eval every 50, patience 4.
Time/cost caps: 1200 s, $1.50 (at $3.3481/h).

## NOT yet done (blocked by owner instruction: no remote execution until explicitly authorized)

- Real-data training parity check vs FP32 (interrupted) — NOT run, NOT passed.
- Stage A training with the candidate — NOT started. The candidate is not yet integrated as the default config.
- Local lint/tests: ruff/pytest unavailable on this machine; not run.
