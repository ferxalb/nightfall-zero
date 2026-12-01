# Foundation F1 — proposed engineering contract

Status: draft, not a change to the official architecture. Read with REPORT.md.

## 1. Model and backend

Keep F0 dimensions and original GRU control. Implement a selectable `reference` or `chunk` temporal backend with identical q/k normalization, gate semantics, reset behavior, parameter layout, output shape and returned FP32 state. Inputs q,k,v `[B,H,T,D]`; alpha,beta `[B,H,T]`; state `[B,H,Dv,Dk]`; reset `[B,T]`; explicit states per sequence and temporal depth. Never carry states across independent sequences. Retain gradient through carried states unless a declared TBPTT boundary detaches it. Mask cross-document next-token targets independently of resetting memory. Padding must not write or contribute to the loss/balance stats. Distinguish valid reset, valid write, and padding.

F1-A is the function-equivalent temporal scheduling control. Changes to initialization are separate ablations. F1-B interleaves the shared temporal core before each expert cycle, with distinct persistent states S[depth]. Never reuse the final temporal state of the full sequence as the initial state for another pass over that same sequence: that would leak the future. For F1-B, states must be streamed at each depth. Two fixed loops until a trained halting mechanism is justified.

Explicitly initialize tied embeddings at candidate sigma=.02 and document other weight initialization. Compare original retention and multi-horizon retention [8,32,128,512] with equal write gate initialization; compare beta=.5 vs the candidate multiscale writes at matched alpha. Initialize gate weights to zero and biases as logits of intended gate values if exact initial horizons are required. Note gate saturation may weaken learning. Test distributions, gradient magnitude and effective time constants on real corpus.

If retention is inadequate, compare head dimensions and optional causal local attention at window 64/128 (GQA optional) at matched measured compute and report state bytes. Local attention must honor resets and padding. Do not add it by default; isolate recall benefit first.

## 2. Router, halting and growth

Keep original selected softmax weight for Top-1. Router logits/probabilities use FP32; sparse and dense oracle must agree for identical route assignments, including all tokens on one expert and empty experts. No token dropping, global time-ranked capacity or future-dependent routing. Grouping can change execution order, never assignment semantics. Log per-loop load, utilization, entropy, empty-expert fraction, gradient norms and route transitions. Balance loss is a training auxiliary, never a forward dependency between sequences. Use valid tokens only; active expert population in the normalization and coefficient. Do not mistake balanced utilization for useful specialization.

Adaptive halting later: token-local/prefix-causal decision, fixed max depth, cumulative mask so a halted token does not re-enter deeper computation. Decide whether skipped valid tokens still apply a causal decay at deeper stages (beta=0, alpha as specified) or leave state unchanged (beta=0, alpha=1), and test this convention for batch/stream equivalence. Reset overrides both at document boundaries. Skipped expert evaluation is not equivalent to zero cost if a temporal pass remains necessary. Use fixed depth controls at equal compute and separate quality vs actual latency. No halting implementation in F1 probes.

Transactions: add inactive expert excluded from softmax, route assignment, balance and optimization until an activation experiment. Keep parent checkpoint immutable. Candidate activation is a separate change, not guaranteed preserving. For rank growth append nonzero A rows and zero B columns, preserve scaling and old parameters/optimizer moments. Test new B gradient, then A gradient after update. For stage or loop growth freeze old residual scales; exactly one zero initialization mechanism as described in REPORT. Preserve optimizer groups, moments, RNG and model/checkpoint topology metadata, and reject inconsistent states. Copying an expert does not guarantee router preservation. A plastic residual parallel to a nonlinear SwiGLU cannot generally be algebraically folded into its existing stable nonlinear branch; consolidation must retain a separate linear path or use tested distillation/retraining. No claim of continual learning from this parameterization.

## 3. Integration gates (proposed, freeze before execution)

- CPU exact architecture: run full repo suite, finite outputs/gradients; check causal prefix, document isolation, batch isolation, streaming, all route assignments, reset at chunk boundaries and padding. Operator FP32 parity atol/rtol 2e-4 with reported absolute/relative maxima. Run long sequence, extreme gates and irregular chunks; report near-tie route flips separately. Tests in this bundle are a subset, not acceptance of production integration.
- H100: compare official/optimized kernel and oracle on actual RINA shapes; forward/backward and complete optimizer update; BF16 tolerances chosen from measured reference envelope before speed/quality comparison; keep FP32 gate/state accumulation where needed. Profile compilation/startup separately, nonpadding supervised tokens/s, bytes/s, VRAM, wall time, estimated/actual billed cost. No arbitrary throughput threshold or claim of 700k/s.
- Data: existing `research/data-policy.md` remains authoritative. No synthetic training text; immutable provenance, human document-level rights approval, exact and near-dedup, source-family splits, freeze eval before tokenizer. Synthetic operator fixtures are not training data. Build and verify approved manifest before real-data training.
- Quality: real-data pilot only after gates. Same tokenizer, input order, seed pairs, frozen validation, and independent final test; use at least three paired seeds. Compare A/B at matched tokens and separately matched measured compute, plus matched parameter/static dense/recurrent controls. Evaluate held-out BPB, retrieval subset from real documents, training stability, cost-to-quality. No promotion based solely on activation gradient or toy recall. Predeclare noninferiority/benefit margins and intervals; no adaptive tuning on final test. Growth and plasticity experiments require later gates and must compare against continuing training at matched compute.

## 4. Staged future repository changes

Suggested PR layout, not yet uploaded:

- `research/foundation/f1/REPORT.md`, `CONTRACT.md`, probes and JSON results
- `src/rina/architecture/temporal.py`: isolated operator API, explicit reset/padding semantics
- `src/rina/architecture/foundation.py`: backend and interleaved topology behind flags, unchanged F0 behavior by default
- `tests/unit/test_temporal.py`, `tests/unit/test_foundation_f1.py`: independent reference-based tests
- `configs/models/foundation-f1.yaml`: A/B and initialization settings, no training launch

Use one reviewable implementation commit after reproducibility checks. No changes to main without explicit review; no GPU launch or new data source approval implied.
