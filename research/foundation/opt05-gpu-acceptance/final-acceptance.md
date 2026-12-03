# OPT-05 final GPU acceptance — PASSED / CLOSED

Recorded 2026-12-03T04:16:39.634412+00:00. All three authorized gates passed sequentially, one execution each, zero retries. Canonical Linux CPU acceptance remains 716 passed, zero failed/skipped, 5,575,944 parameters. No additional local tests, source/architecture/tolerance/default changes, dependency installation, real-data training, OPT-06 or push. Prior failed and successful evidence is preserved. The earlier report.md/preflight.json in this directory describe the superseded $1.45 authorization; this report and runs.json describe the executed $3.00 authorization.

## Reproducibility and authorization

Accepted, locally rechecked and remotely verified source-tree SHA-256: `9522ad360ebc1ada3f5b8cceb007bb3731850a3621df473104ee4b868fa1328b` (85 files). Full file manifest: source-manifest.json. Base commit: `a2db5d0e5543e58fb387194e62905e776dce0fae`. Full plans, app IDs, approval-file locations and costs: runs.json. Fresh approvals remain outside Git. Combined accepted conservative exposure $1.84873392, cap $3.00. Original prepared jobs were executed without modification.

- `gpu_opt05_parity`: `11ad622228dbbd410230627dc00b7d0d3c14ccb62bd08ea499f0109766171faf`; app `ap-E8HREXaDQTQ0IiNQg1r458`; PASS.

- `gpu_exec_matrix`: `321d76f6cbf4f0d12eac48de571129208e8463e3c286fce7884223666b8cd430`; app `ap-ZT0S1LxZHIxrnbmW7MyXHZ`; PASS.

- `gpu_train_step`: `9d4d01480693297ec74334c288ceb2ad9e6c3f7179707bf08fdf8d28c64dbbd7`; app `ap-cNeKPK5447mqsIItNHTDwi`; PASS.

Hardware for each gate: NVIDIA A100-SXM4-80GB, 85,123,137,536 bytes; compute capability 8.0; driver 620.70.06; CUDA runtime 13.2; torch 2.15.0+cu132. FP32, TF32 disabled, eager execution, no compilation. Python 3.11 Debian image uses existing frozen uv.lock, neural/dev extras. Source verification occurs remotely before each body. No real corpus was mounted; disposable random-initialized models and random-token test fixtures only. Timing/equivalence fixture seed 0; resume sequence uses seed 100+s and fresh reconstruction seed 1. Full fixture, warmup, iteration, threshold and job-body definitions are pinned by the source digest. The existing hardware preflight includes dtype kernel smoke checks; all acceptance/performance measurements here are FP32.

## Numerical parity

Each candidate B–F was compared with the full loop/sequential/reference-loss oracle at B8 T512, with unchanged atol=rtol=2e-4 and worst parameter-gradient relative L2 limit 1e-3. A retains its prior oracle acceptance. Every candidate had zero routing flips in both loops and matching gradient-presence sets. Large max-relative element errors around near-zero reference values are not the acceptance criterion.

| Variant | Logits max abs | State max abs | Balance max abs | Worst gradient rel-L2 |
|---|---:|---:|---:|---:|
| B | 1.82e-06 | 9.54e-07 | 0 | 9.22e-07 |
| C | 1.79e-06 | 9.54e-07 | 1.19e-07 | 9.32e-07 |
| D | 1.76e-06 | 1.07e-06 | 1.19e-07 | 1.2e-06 |
| E | 1.76e-06 | 1.07e-06 | 1.19e-07 | 1.2e-06 |
| F | 1.79e-06 | 9.54e-07 | 1.19e-07 | 9.13e-07 |

Repeated-index backward determinism passed bitwise for v1/onehot and v2/index. Grouped v2 dispatch reported zero host-sync aten operations and no CUDA sync-debug error. Raw results: gpu_opt05_parity.json and its complete log.

## Execution matrix A–F

A = loop/chunk/reference loss; B = loop/chunk/ignore_index; C = loop/chunk_wy/ignore_index; D = grouped onehot/v1/chunk_wy/ignore_index; E = grouped index/v2/chunk_wy/ignore_index; F = loop_fused/chunk_wy/ignore_index. T512 throughout. Same seeded weights and inputs, 2 warmups, 5 rotated rounds × 5 back-to-back forward/loss/backward steps; no optimizer. All 60 rows completed, no OOM/time skips. Matrix elapsed 246.955 s. Values below are median supervised tokens/s; all repeats, uncertainty, memory and per-operator profiles are preserved in gpu_exec_matrix.json.

Chunk 64:

| Batch | A | B | C | D | E | F |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 90,561 | 86,907 | 170,661 | 207,642 | 223,165 | 184,164 |
| 32 | 165,128 | 168,602 | 275,142 | 253,673 | 304,250 | 284,364 |
| 64 | 247,920 | 258,252 | 317,718 | 273,830 | 333,942 | 320,445 |
| 128 | 316,352 | 327,976 | 343,335 | 286,027 | 351,277 | 344,675 |
| 256 | 344,100 | 357,916 | 363,786 | 296,113 | 366,722 | 364,365 |

Chunk 128:

| Batch | A | B | C | D | E | F |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 111,800 | 112,138 | 164,294 | 203,700 | 221,087 | 175,582 |
| 32 | 194,159 | 196,875 | 252,835 | 247,279 | 296,355 | 266,338 |
| 64 | 280,989 | 290,405 | 305,491 | 266,501 | 323,294 | 308,395 |
| 128 | 315,862 | 327,839 | 332,304 | 278,627 | 339,796 | 333,349 |
| 256 | 338,882 | 352,702 | 350,840 | 287,687 | 353,530 | 350,776 |

Fastest measured combination: E, B256, T512, chunk 64: **366,722 supervised tokens/s**, 307.759 ms/step, 112,862 supervised of 131,072 processed tokens per step. Allocator peak 28,696,171,520 bytes (26.725 GiB). Same-shape speedup vs A: 1.06574× median, conservative pairing range [1.06455, 1.06848]. Overall matrix maximum allocator peak 30,262,214,144 bytes (28.184 GiB), below the 60 GiB cap. These are allocator peaks, not total device usage.

## Calibration and recommended execution

Applied the existing calibration_from_matrix and select_execution policy without modification. calibration.json and policy-decisions.json preserve its inputs and decisions. E/chunk64 passes the >3% gain requirement in every repeat pairing against canonical A at every measured batch (16,32,64,128,256). It also passes at both neighbors for the recorded intermediate queries (24,48,96,192). Recommendation for this A100, FP32, T512 workload: grouped/index/v2 + chunk_wy + ignore_index, chunk_size=64, grouped_blocks_per_expert=8. Use B256 for the fastest measured supervised forward/backward workload; the complete optimizer-step evidence is limited to effective B64. The policy does not extrapolate outside the measured batch/sequence/device/precision range and still enforces memory fit. Existing defaults remain unchanged. E is the measured winner; its small large-batch advantage over C/F is not itself a claim of >3% separation from those alternatives.

## Grouped bottleneck and synchronization attribution

At N131072: v1 column-scan slots 22.933 ms vs v2 flat scan 0.249 ms; repeated-index gather forward/backward 14.058 ms vs unique-slot scatter 0.942 ms; onehot vs index weight selection 0.360 vs 0.308 ms. Whole expert update forward/backward: v1 64.846 ms, v2 29.122 ms, loop 30.718 ms, loop_fused 30.599 ms. At N8192 the corresponding whole updates are 5.554, 3.631, 7.379, 6.132 ms. These isolated timings localize the large-batch regression primarily to slot construction and repeated-index backward, rather than weight selection; they are not additive whole-model time estimates. v2 also reduces bound blocks 72→71 and padded rows 16384→14336 at N131072.

B256 operator attribution confirms D spends 48.552 ms (12.77%) on cumsum and 26.352 ms (6.93%) on _index_put_impl_. E’s leading costs are mm 112.592 ms (36.69%) and bmm 73.322 ms (23.89%). Full attribution/coverage is in the matrix result.

The earlier solver-imposed synchronization hypothesis is superseded by direct measurement. C has 20 sync-debug events: 16 from dispatch nonzero and 4 from scalar reads inside aten::cumprod_backward. D/E have only the latter four. Parent chains show cudaStreamSynchronize ← _local_scalar_dense ← item ← cumprod_backward. Isolated solve_triangular forward/backward has zero sync-debug events; chunk_wy operator forward/backward has two per call. The four full-model events therefore come from cumprod backward over two temporal loops, not the triangular solve. Mandatory measurement-boundary device synchronization is recorded separately. Grouped optimizer execution additionally requires one ExpertActivity release host read per optimizer step. The prepared scope retains these events; no replacement is attempted.

## Complete optimizer steps, accumulation and resume

Separate disposable AdamW(lr=1e-3, weight_decay=0.1) measurements: effective B64, T512, 2 warmups then 5 iterations per row. Complete steps include zero_grad, forward, loss, backward, grouped activity/release where applicable, and AdamW update. Event timing follows the existing harness; it excludes real data loading, tokenization, packing, checkpoint I/O and external trainer logging. It is not end-to-end corpus-training throughput.

| Variant | Microbatches | Full supervised tokens/s | F/loss/B-only tokens/s | Full step ms | Peak GiB |
|---|---:|---:|---:|---:|---:|
| A | 1 | 224,827 | 225,787 | 125.523 | 6.519 |
| A | 2 | 140,775 | 141,284 | 200.469 | 3.324 |
| A | 4 | 63,946 | 64,236 | 441.326 | 1.716 |
| C | 1 | 297,645 | 299,599 | 94.814 | 6.581 |
| C | 2 | 222,426 | 225,305 | 126.878 | 3.353 |
| C | 4 | 143,196 | 144,635 | 197.080 | 1.739 |
| D | 1 | 266,851 | 270,156 | 105.756 | 6.867 |
| D | 2 | 244,221 | 246,695 | 115.555 | 3.598 |
| D | 4 | 190,596 | 194,207 | 148.067 | 1.949 |
| E | 1 | 319,217 | 324,103 | 88.407 | 6.855 |
| E | 2 | 282,827 | 286,781 | 99.782 | 3.586 |
| E | 4 | 198,506 | 201,179 | 142.167 | 1.940 |
| F | 1 | 309,883 | 311,736 | 91.070 | 6.602 |
| F | 2 | 248,982 | 250,106 | 113.345 | 3.368 |
| F | 4 | 161,838 | 163,357 | 174.378 | 1.754 |

Best complete step: E, K1/microbatch64, **319,217 supervised tokens/s**, 88.407 ms; F/loss/B only 324,103 tokens/s. AdamW median phase 1.081 ms; activity 0.013 ms; release 0.066 ms. Parameter bytes 22,303,776; optimizer-state bytes 44,607,752; allocator peak 7,360,582,144 bytes. Phase medians need not sum to the median total.

CE-only gradient accumulation K1 vs K4 passed: worst relative L2 A=1.5053e-6, E=1.4909e-6, matching None sets. Backend gradients vs A at K2 with balance coefficient 0.01 passed (worst C=8.1684e-7, D/E=1.27695e-6, F=9.7933e-7).

Auxiliary discrepancy: CE is reweighted by supervised-target counts and is accumulation-equivalent; balance is weighted by valid-token counts and uses each microbatch’s product of batch means. For K>1 this generally differs from the concatenated-batch product. The existing CPU test proved nonzero discrepancy and the CPU gate passed it. The prepared GPU protocol does not emit the scalar K1-vs-K>1 balance discrepancy, so no numerical GPU discrepancy is claimed. Backend comparison at the same K remains valid; changing K changes this auxiliary estimator. No extra job or scope expansion was used to fill this reporting limitation.

Checkpoint/resume passed for A and E: model parameters, AdamW exp_avg/exp_avg_sq and per-parameter steps exactly match uninterrupted execution (max absolute difference 0), with repeat-run difference 0. Both are bitwise identical. The check saves at step 2 of 4 into a temporary directory, reconstructs model/optimizer and restores; no trained checkpoint is retained. Other backends/cross-backend GPU resume are not additional claims of this protocol.

## Historical comparison

| Evidence | Shape / scope | Throughput |
|---|---|---:|
| Original F1 | B16 T512; forward/backward; processed-token accounting; no AdamW | 144,053 processed tokens/s |
| OPT-01–04 | B256 T512 C64 loop/chunk/ignore_index; forward/loss/backward; no AdamW | 355,811 supervised tokens/s |
| OPT-05 matrix best | B256 T512 C64 E; forward/loss/backward; no AdamW | 366,722 supervised tokens/s |
| OPT-05 complete step best | effective B64 T512 C64 E K1; includes AdamW | 319,217 supervised tokens/s |

OPT-05 best matrix is 3.07% above the archived OPT-01–04 best (historical cross-run comparison, not the new within-run uncertainty interval). The new B256 B row is 357,916 supervised tokens/s, and E is 2.46% faster than B in this run. Original F1 differs in batch, token accounting and timing method; dividing the headline numbers would not establish an equivalent-workload speedup. Complete AdamW steps at B64 must not be ranked against optimizer-free B256 as if the scope were equal. No language-learning result is implied.

## Billing and closure

Provider resource billing was read after each gate and again after completion. All three apps completed; final app state snapshot is app-status-final.json. Per-app GPU/CPU/memory line items remain in billing-final.json.

- gpu_opt05_parity: provider-reported $0.01361306.

- gpu_exec_matrix: provider-reported $0.19058203.

- gpu_train_step: provider-reported $0.01966315.

Total provider-reported actual charges as of 2026-12-03T04:16:39.634412+00:00: **$0.22385824**, remaining authorized budget **$2.77614176**. Billing may lag; this is the observed provider snapshot, not a guaranteed final invoice. The accepted all-job exposure remains $1.84873392, within $3.00.

**OPT-05 is formally closed: CPU gate and all three GPU gates passed.** Next milestone is F2 First Learning. No next optimization cycle or training is begun. F2 integration plan: f2-first-learning-plan.md.
