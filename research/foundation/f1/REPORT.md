# NIGHTFALL ZERO — RINA Genesis Foundation F1 research ledger

**Status:** local research candidate; no training, CUDA, or repository update.  
**Date:** 2026-11-30 (America/Lima).  
**Reference:** `foundation/f0-core`, commit `e82839ea1ef1e08b5d82709ff75453037b7ae6a1` (previous F0 draft).  
**Environment:** Python 3.13.5, PyTorch 2.10.0+cpu, one CPU thread. No GPU available. All random tensors are operator test fixtures, not training data. All numerical outcomes are local CPU results, not language-model benchmarks. The F1 prototypes are standalone reimplementations, not a modification or byte-identical checkout of F0.

## Executive decision

GO for integrating the mathematically equivalent block operator behind an explicit backend flag, preserving F0 as an oracle. F1-B (interleaved temporal/expert processing with independent state per loop and shared weights) is a candidate for a controlled comparison, not a quality winner. NO-GO for full pretraining or a claim of accelerated GPU performance until the gates in `CONTRACT.md` pass. Do not change the data policy. No GPU spending incurred by these probes.

## E1 — Operator parity

`probe.py` compares `seq` and `block` from `f1_reference.py` with full intended head dimension (4 × 64) on FP32 CPU. Three seeds; five cases per seed: sequence/chunk 512/32, 512/64, 1024/64 with multiscale retention, 512/64 with saturated gates and 513/64 with resets every seven positions. Nonzero initial states; additional midpoint resets. Six inputs differentiated (q, k, v, alpha, beta, state). Vector-Jacobian products use random cotangents normalized by square root of element count. Assert atol=rtol=2e-4 for outputs, final state, and all six gradients. All 15 pass. Observed maxima: output 2.02656e-6, state 1.66893e-6, gradient 5.10365e-7. Largest relative L2 among gradients 8.59528e-7. See `results.json` for per-case detail. This tests the triangular solve, not a fused kernel, and does not demonstrate speed or BF16 parity.

Derivation (column-vector convention): S_j = a_j S_(j-1) + e_j k_j^T, e_j = beta_j(v_j - a_j S_(j-1) k_j). For a block, let P_j=product(a_l, l<=j), D_ji=product(a_l, i<l<=j), D_jj=1. Then e_j + sum_(i<j) beta_j D_ji (k_i^T k_j)e_i = beta_j(v_j-P_j S_in k_j). Solve a unit-lower-triangular system; read y_j=P_j S_in q_j + sum_(i<=j) D_ji e_i(k_i^T q_j). The final block state uses the same expansion with q removed. Reset before token j by setting its effective a_j=0; the write at j still occurs. Avoid ratios of products, which break at zero/reset and can underflow. For normalized keys and fixed gates in [0,1], the Jacobian wrt the previous state is right multiplication by a_j(I-beta_j k_j k_j^T), hence nonexpansive in Frobenius norm. This is not a proof of bounded end-to-end network gradients or long-term memory.

## E2 — Associative recall capacity

20 random dictionaries per configuration. Unit random keys and values, a=1, beta=1; write each association once, read all keys from the final state without modifying it. Score top-1 cosine retrieval against the dictionary's own values. No training, no independent claim of statistical generalization. Number of candidate values changes with dictionary size, so chance also changes. At 64-dimensional heads: 8/16/32/64/128/256 associations yield 100/100/99.6875/91.5625/54.3359/25.7031% correct. At 128 associations, earliest quarter 6.875%, latest quarter 99.84375%. Recall at 128 associations across head widths 16/32/64/128: 8.4375/21.0156/54.3359/98.0078%. These are not capacity bounds on trained RINA. Larger head widths change state size quadratically at fixed head count; changing head count changes capacity and must be tested separately.

## E3 — Interference vs. explicit decay

128 independent random realizations per half-life, initial unit key/value outer product, followed by 512 random writes at beta=1. Query original key after 8,32,128,512 writes. Alignment is the dot product with the unit original value, not classification accuracy. At lag 128, half-lives 8,32,128,512, infinity give mean alignment .001508,.012492,.073949,.120891,.142720. Without decay, alignment at lag 512 is .002875, near zero (no confidence interval estimated). For independent isotropic unit keys and zero-mean independent values, E[S_j|S_(j-1)] = alpha(1-beta/d) S_(j-1). This explains additional expected forgetting under the fixture; learned keys and gates need not obey its assumptions.

## E4 — Write-strength tradeoff

`integration_probe.py`: 128 realizations, initial association written at full strength, 128 subsequent writes at constant beta, no decay. At beta=.25: first alignment .597019, subsequent-association retrieval .942871, first-association retrieval 1.0. At beta=1: .121856, .541626, .015625. At beta=0, original association preserved, new associations retrieved at .004211 (chance-scale). Not an estimate of optimal language-model gate settings. Proposed paired initialization arms: uniform beta=.5 vs [0.5,0.25,0.1,0.05]; compare with matched retention. Use real data under existing policy for all training.

## E5 — Causal interleaved memory

`integration_probe.py` uses a reduced toy model (width 32, four experts, generic MLPs, not the exact F0 cell). Two fixed loops, shared temporal weights, one state in A and two states in B. Three seeds × two variants: sequential/block outputs and parameter gradients, prefix causality, streaming, batch isolation, document reset. All six pass. Earlier post-expert activation gradient from last-token squared-logit diagnostic is exactly zero in A, nonzero in B (.022397/.021234/.012218). This proves a computational path only.

`faithful_probe.py` repeats with F0-style SwiGLU + rank-16 plastic experts, full default width 256, 8 experts, 8192 vocabulary, and 5,575,944 parameters. Three seeds × two variants, 19 tokens, reset at position 11, block size 8. All six pass. Maximum output/state/parameter-gradient discrepancy 9.835e-7 / 2.534e-7 / 2.329e-6. Max future-perturbation / streaming / document-reset difference 7.153e-7 / 8.494e-7 / 7.749e-7. A earlier gradient=0 for all seeds, B=.042634/.044310/.054119. No language learning. Full-width probe is not the entire repository integration and does not test balance loss, mixed precision, throughput or all training interfaces. A and B have identical stored parameter counts, but B executes one additional temporal pass and doubles temporal state (64 to 128 KiB FP32 per sequence).

## E6 — Structural growth counterexamples

`probe.py`: random logits (1024×8). Append ninth expert logit -4; none selects the ninth, yet old probabilities change (max .001708746). Explicit exclusion using -inf restores old probabilities exactly in this fixture. All active experts must be included in the original normalization; candidate inactive experts must also be excluded from balancing statistics. Rank expansion [A; A_new], [B,0] preserves outputs (observed max delta 0); requires optimizer migration and scale preservation to be safe in a real model.

`integration_probe.py`: y=x+alpha Wx. Zero gate and random W preserves y, gate grad .100872, branch grad 0. Zero gate and zero W preserves y but both gradients are 0; dead start. Unit gate and zero W preserves y with branch grad .955828. Use exactly one zero mechanism, not both. For a nonlinear stage, prefer zero terminal projection with nonzero internal weights or a learnable zero gate with nonzero branch. A global top-1 quota over three time positions changes the earlier selection when only future score changes (.2→.9); reject future-dependent dispatch/halting for causal inference. Also, changing loop count from 2 to 3 changes the existing residual scale if code divides by the current number of loops: freeze old per-loop scales and introduce any additional residual loop with a preserving gate.

## Research references (mechanisms, not validation of RINA)

- Yang et al., Gated Delta Networks, ICLR 2025: https://arxiv.org/abs/2412.06464
- Arora et al., Simple linear attention language models balance the recall-throughput tradeoff, ICML 2024: https://proceedings.mlr.press/v235/arora24a.html
- Kim et al., Mixture-of-Recursions, NeurIPS 2025: https://arxiv.org/abs/2507.10524
- Chen et al., Net2Net, ICLR 2016: https://arxiv.org/abs/1511.05641
- Fedus et al., Switch Transformers: https://arxiv.org/abs/2101.03961
- The Impact of Initialization on LoRA Finetuning Dynamics, NeurIPS 2024: https://arxiv.org/abs/2406.08447

## Reproduce

From this directory, Python with PyTorch 2.10.0 CPU:

```sh
python f1_reference.py
python probe.py
python integration_probe.py
python faithful_probe.py
```

JSON files are the raw recorded results of the latter three commands. `f1_reference.py` is the earlier standalone operator oracle; its original suite is distinct from the 15 new operator cases. The probes are CPU-only research code, not production or training code. Do not treat the artificial inputs as a training corpus.
