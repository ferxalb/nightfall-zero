# Foundation F0 — gates and experimental protocol

No training launch is authorized by this document. Proposed GPU budget cap:
USD 10 total infrastructure for initial profiling and pilots, subject to approval.
Never use generated training text. Follow research/data-policy.md, including
immutable provenance, document-level reuse review, approval, near-deduplication
and source-family split isolation. Freeze validation/test before fitting tokenizer.

## Gates

1. CPU: causal prefix invariance, state isolation, streaming parity, document
   reset, finite gradients, router and plastic gradient flow. Synthetic tensors
   are unit-test fixtures only, never training data.
2. CPU/GPU: parallel-vs-reference output and gradient parity, BF16 stability,
   independent plastic updates, checkpoint/resume, function-preserving growth.
   Establish precision-specific tolerances before running comparisons.
3. Data: approved manifest, frozen splits, tokenizer and packed document
   boundaries; exclude cross-document next-token targets.
4. Profiling: full forward/backward/optimizer update, actual nonpadding targets,
   peak VRAM, measured FLOPs and wall time, compilation and startup separately.
5. Real-data overfit smoke, followed by a bounded pilot only after prior gates.

## Scientific comparison (proposed)

Dense delta one loop; dense delta two loops (shared); sparse delta one loop;
RINA sparse delta two loops; external small Transformer. Retain legacy GRU
as a temporal control. Match FLOPs and parameters in separate comparisons;
same tokenizer, data order, evaluation protocol and three paired seeds.
Pilot target 10–30M sampled tokens per arm; budget and horizon may change
after profiling, before evaluation. Report held-out BPB, loss, load distribution,
tokens/s, bytes/s, elapsed time and cost-to-quality. Use independent frozen test
only for final comparisons. No autonomous growth claim at F0.

Local reference verification: Python 3.13.5, torch 2.10.0+cpu, three new tests
passed on reduced dimensions; no GPU, real-data or full-suite evidence yet.
