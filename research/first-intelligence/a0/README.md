# A0-deep: how to use the A100 better, and what larger RiNA costs per token (prepared 2026-12-04; NOT launched)

One registered job, `gpu_a0_deep`, on ONE A100-80GB, one owner signature. Body `infra/modal/a0_deep.py`, plan and
approval check `infra/modal/a0_deep_plan.py`, launcher `.github/workflows/a0-deep.yml`, unsigned draft
`authorization-a0-deep.draft.json` (generator `make_draft.py`). Throwaway random-init models, `torch.randint` test
tensors (`checks._fixture`, with padding and resets); no data, no snapshot, no checkpoint, no training authorization.
F5 A0 (`gpu_f5_profile`) is untouched and stays a separate, parallel job.

Evidence labels: [A] archived in the repo, [D] derived, [U] unverified. Nothing below is an A100 result of this job.
`cpu-dryrun.json` is a **CPU dry run on tiny shapes**: it shows that the body runs and emits the schema. It is not GPU
evidence.

## Starting point [A]

`research/foundation/acceptance.md`: FP32 with TF32 off, no compile. The best total is 413k tokens/s (B256), about 45%
of the FP32 SIMT peak [D]. Below B≈64 the step is launch-bound. The 8192-way tied head is about 59% of the MACs
(architecture §6). Nothing has measured Tensor Cores, TF32/BF16, compile, fused AdamW, the engine's `foreach=False`
AdamW or sizes above F1.

## Hypotheses (each answered by named arms)

| | hypothesis | arms |
|---|---|---|
| H1 | FP32 SIMT GEMMs dominate the time, and Tensor Cores are idle (0% of GEMM time) | `F1/fp32/engine` profile |
| H2 | TF32 or BF16 on the GEMMs gives ≥1.5× tokens/s inside the pre-registered parity | `F1/tf32`, `F1/bf16sel`, `F1/bf16`, `*/fast` |
| H3 | The engine's per-parameter AdamW (`foreach=False`) and clipping are a visible share of the step | `F1/fp32/foreach-adamw`, `fused-adamw` |
| H4 | The exact chunked CE removes the [B·T,V] logits (lower peak memory) with no loss in speed | `fused-adamw+chunked-ce` (+ parity) |
| H5 | `torch.compile` fuses the norm, elementwise and dispatch kernels and cuts launches and memory-bound time | `F1/*/compile*` |
| H6 | The backend choice that wins at B64 is known: chunk vs chunk_wy, C32/64/128, loop vs grouped | `F1/fp32/<backend>` |
| H7 | Cost per token grows sub-linearly in parameters up to d768, because F1 under-fills the GPU | scaling ladder |

## What each arm measures

The canonical step is B64, T512: forward, loss, backward, the grouped release, clip 1.0 and AdamW. There are 3 warm-up
steps and 10 timed steps (medians).

- **Every arm** records:
  - parameters, and FLOPs per step counted by `FlopCounterMode` (forward + backward)
  - achieved TFLOP/s, and its utilization against the FP32 19.5 TF peak and against the arm's nominal peak (TF32 156, BF16 312)
  - tokens/s and supervised tokens/s, the host issue time, and peak allocated and reserved memory
  - USD per 1B tokens at the list-price rate of `plan.py`, both GPU-only ($0.000747/s) and the training container (A100 + 2 cores + 16 GiB, $0.00080872/s)
- **Detail arms** add one `torch.profiler` step:
  - device time by category: `gemm_head`, `gemm_recurrence` (forward), `gemm_other`, `gated_delta_solve_scan`, `moe_dispatch_gather_scatter`, `softmax_ce_logits`, `router_softmax`, `norms`, `embedding`, `optimizer`, `grad_clip`, `compiled_triton_fused`, `copy_memset`, `elementwise_other`
  - the top 25 kernels, and the Tensor Core share of GEMM time (a heuristic from kernel names)
  - kernel count, launch-API calls, sync calls, and device-busy time (interval union) against wall time and against unattributed time
  - for the top 10 memory-bound ops, a lower bound on read bandwidth as a fraction of HBM (2039 GB/s)
- **Parity arms** run a step-0 forward + backward on identical weights and the same batch, against FP32 eager with TF32
  off. They compare CE, balance, route flips and gradient rel-L2 (global and worst parameter). Tolerances are set in
  advance in `a0_deep.py`:
  - FP32-class arms (fused CE, backends, FP32 compile): CE and balance 2e-4, gradient rel-L2 1e-3, route flips 1e-3.
  - TF32 and BF16 arms: the calibrated `research/foundation/bf16_thresholds.json`.
- **Precision arms:**
  - `tf32`: global TF32 matmuls, which includes the recurrence matmuls.
  - `bf16sel`: autocast BF16 that keeps FP32 everything §5 requires: q/k norm, α/β gates, state and recurrence, router logits and softmax, balance, CE. The tied head GEMM is also kept in FP32.
  - `bf16`: the same, but the head GEMM runs in BF16 and the CE in FP32. This is the definition used by the repo's existing BF16 calibration.
- **Fusion arms:**
  - fused AdamW (`fused=True`)
  - the exact chunked CE `rina.training.fused_ce`: never materializes [B·T,V] logits, no recompute, no filtering
  - `torch.compile` default and `max-autotune-no-cudagraphs`; compile time is recorded separately (`first_call_s`, `compile_s_estimate`), along with graph breaks
- **Scaling ladder:** d256 (F1, 5,575,944 parameters), d384, d512, d768, d256-L4 and d512-L4. Head dim is 64, hidden is 2d, with 8 experts, rank 16 and V 8192. Each size is measured under three recipes: FP32 engine, TF32+fused AdamW+chunked CE, and BF16+fused AdamW+chunked CE.

Arm order is priority: baseline, precision, fusion, scaling, backends, compile. An arm starts only if the remaining
700 s internal budget covers its reserve (eager 20 s, compile 150 s, max-autotune 240 s). A SIGALRM cap stops any arm
by 760 s. An arm that is OOM (60 GiB allocator cap), fails or times out is recorded, and the next arm runs.

## Decision rules (pre-registered; `summary` in the record computes the inputs)

1. **Training execution for F1** is `summary.best_f1_eligible`: the arm with the highest tokens/s among those that
   (a) completed with finite losses and (b) passed their parity class. An arm that differs from the FP32 baseline
   only in its AdamW implementation is also eligible.
   - Adopt the arm only if it reaches ≥1.10× the baseline.
   - If the winner is reduced precision, also report `best_f1_fp32_class`. Reduced precision then needs a short real-data training-parity check in the campaign pilot before it becomes the default, because step-0 parity is not training-curve parity.
   - `bf16` (BF16 head) is chosen only if it beats `bf16sel` by ≥1.10×. Otherwise use the §5-strict `bf16sel`.
2. **Compile** is adopted only if:
   - it passes parity;
   - it gives ≥1.10× over the same recipe in eager mode;
   - `compile_s_estimate` is <5% of the planned run's wall time.
3. **Backends:** take the fastest parity-passing backend at the chosen batch. Defaults change only by owner decision.
4. **Sizes:** `summary.scaling[recipe][size].usd_per_1b_tokens` (with `cost_per_token_vs_d256` and peak memory) fixes
   the token budget each size gets at equal USD in the campaign.
   - "More learned capability per dollar" is **not** measurable here, because random tokens cannot measure learning. It is decided by the campaign: equal-USD runs per size on the admitted corpus snapshot, ≥3 seeds, held-out bits/byte.
   - A larger size is worth it only if its held-out loss at equal USD beats F1 by more than the seed spread.
   - Sizes whose peak memory at B64 exceeds 60 GiB, or whose cost per token is >4× F1, are dropped before the campaign.
5. Any arm with `status != ok` is reported, never imputed. If `F1/fp32/engine` fails, the record is `ok: false` and no
   decision is taken.

## Cost (list prices of `plan.py`, read 2026-12-02; estimates, not caps)

Plan `gpu-a0-deep`: A100-80GB ×1, 4 cores (Inductor and Triton compile workers), 24 GiB, timeout 840 s, 0 retries, plus a
$0.25 image-build allowance. The allowance is labelled and unmeasured: this job ships its own image, which is the
shared lock image plus `gcc` for Triton's launcher. Rate $0.00085268/s.

- **Expected: $0.7616** (600 s + allowance).
- **Worst case: $0.9663** (840 s × 1 + allowance).
- This is within the existing A0 limit of **USD 1.00**, so no new limit is requested.
- Plan sha256 `df30a275c84b57bf4c143102e8c2032595fe1e899325d86c68ba418671fa69c3`.

The approval check (`require_plan_approval`) refuses an approval if any of these fail: plan digest, non-empty approver
and `signed_on`, action `gpu-a0-deep`, owner, the exact source-tree sha256, limit "1.00" ≥ worst case, and
`implies_no_training_authorization: true`.

## Owner action (one line; run from the repo root on this branch)

The draft binds the current source tree. If `src/`, `infra/`, `tests/` or `scripts/` changed since then, first run
`PYTHONPATH=src:. python research/first-intelligence/a0/make_draft.py` and review the result. Then:

```
D=research/first-intelligence/a0; python -c "import json,datetime;d=json.load(open('$D/authorization-a0-deep.draft.json'));d.update(approver='Fernando Albornoz',signed_on=str(datetime.date.today()));json.dump(d,open('$D/authorization-a0-deep.signed.json','w'),indent=1,sort_keys=True)" && echo '{"a0": "'$D'/authorization-a0-deep.signed.json"}' > $D/LAUNCH && git add $D/authorization-a0-deep.signed.json $D/LAUNCH && git commit -m "auth(a0): owner signs gpu_a0_deep (USD 1.00 limit)" && git push origin HEAD
```

The push of `LAUNCH` triggers `a0-deep.yml`. Its preflight runs locally with no Modal call and checks the signature,
the tree and the limit. The job then runs `modal run -m infra.modal.app::run_job --job gpu_a0_deep --authorization
<signed>` and commits its JSON evidence to `research/first-intelligence/a0/results/`.
