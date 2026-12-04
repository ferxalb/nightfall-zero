# IGNITION A100 profiling

The profiling campaign runs independently of IGNITION-01. Its six tasks use one A100-80GB per call and a 120-second provider execution timeout with no retries. The authorization can select any nonempty subset. Tasks use identical seeded fixture batches at B64 × T512, fresh Foundation weights, and six timed optimizer steps after two warmups. The signed allocation is consumed once per campaign ID, including interrupted attempts.

| Task | Change from the FP32 Foundation fixture |
|---|---|
| fp32 | Validated WY C64 / grouped v2 / FP32 AdamW control, plus device copy bandwidth |
| tf32 | Global TF32 sensitivity screen |
| bf16-selective | Autocast eligible projections, keep recurrent operator, gate/router logits and output projection in FP32 |
| fused-loss | Fused AdamW with chunked projection and CE |
| wy32 | WY temporal chunks of 32 instead of 64 |
| compile | Default compiler with fused AdamW, including first-call cost |

Each task commits its start record, parity result, unprofiled timing, and completed kernel analysis to the private `nz-ignition-profile` Volume as those stages finish. The baseline also commits a 256 MiB device-to-device copy measurement ahead of model timing. A compile timeout or profiler failure leaves earlier stages accessible. The GitHub Actions run uploads recovered JSON and any billing rows belonging to its Modal app. Modal billing may settle after CI completes.

Full-step fixture throughput counts supervised targets. The list-price conversion excludes validation, corpus packing, checkpoint I/O, and startup. Device copy bandwidth is effective read-plus-write traffic divided by CUDA event time. The model profile records kernel durations and launch/synchronization calls. Its per-op input-byte estimate and kernel-name Tensor Core classification are heuristics. Measuring actual model DRAM traffic requires hardware counters, for example Nsight Compute's Memory Workload Analysis on a host with counter access. [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

Retain FP32 for IGNITION-01. Fixture gradient parity can screen candidates for a subsequent controlled continuation on identical approved batches and the same checkpoint. It cannot decide validation parity or learning efficiency. The global TF32 task also changes the precision of recurrent FP32 GEMMs internally. Treat it as a sensitivity screen before attempting a narrower projection-only scope. [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)

OPT-05's existing A100 run measured 319,217 supervised fixture targets/s for its fastest full-step variant E at B64/T512/K1. Its K2 run achieved 282,827/s and changed the load-balancing estimator. The reported host synchronization arose inside `cumprod_backward` plus one grouped expert-activity read per update. At B64/T512 with four heads and C64, the WY decay matrix alone is 32 MiB per temporal loop before backward storage. C32 halves that matrix and doubles the number of inter-chunk state transitions. Compare measured kernel and overall step times before replacing the scan. The Gated DeltaNet authors' chunkwise algorithm and Flash Linear Attention implementation are useful kernel references. [OPT-05 evidence](../../foundation/opt05-gpu-acceptance/final-acceptance.md) · [Gated Delta Networks](https://arxiv.org/abs/2412.06464) · [Flash Linear Attention implementation](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gated_deltanet.py)

The estimate for all six tasks is $0.8639296 at checked Modal list prices, including a $0.25 image-build allowance. It is an estimate of the configured execution envelope. The actual campaign cost comes from Modal billing for the dispatched app. [Modal pricing](https://modal.com/pricing)

Before dispatch, generate the exact digest of the committed execution tree with `python -c 'from pathlib import Path; from infra.modal.checks import source_digest; print(source_digest(Path("."))["sha256"])'`. The owner records that digest and their approval in a copy of `authorization.draft.json`. The paid workflow triggers only when `research/first-intelligence/ignition-profile/LAUNCH` changes. That file contains the signed authorization's repository-relative path under the `authorization` key and its ID under the `campaign` key. The committed draft is unsigned.
