# RINA Genesis — Foundation F0

> **Superseded by `research/architecture.md` (canonical F1).** F0 = `temporal_schedule: single` + default initialisation; kept as the oracle/control. Statements here that differ from the canonical file (e.g. padding, target masking, init) are resolved there.

Status: CPU reference candidate, not a validated or trained model. No pretrained weights.
Preserve the original GRU cell as an independent control. This proposal does not
replace the existing genesis.yaml until reviewed.

## Mathematical contract

One temporal stage, eight independent experts, Top-1, two fixed depth cycles.
Width 256; four heads of dimension 64; expert hidden width 512; rank 16;
vocabulary 8192; initial context target 512. Tied input/output embeddings.

For each sequence and head, maintain an explicit FP32 state S (64 by 64).
Normalize q and k; sigmoid gates a and beta. On each token:
Sbar = a*S; S = Sbar + beta*(v-Sbar*k)*k^T; read S*q.
State is reset before marked document starts. It is returned explicitly, never
stored in the module. The reference is sequential and not a production kernel.

Each expert F(z) = Wd(SiLU(Wg*z) * Wu*z) + B*A*z, B initially zero.
Use RMSNorm and trainable loop embeddings; router p = softmax(Wr*z).
Select argmax(p), retain its original probability for gradient flow,
and add p_i*F_i(z)/number_of_loops to the residual stream.
Execute only selected rows; no capacity drops. Ties follow torch.max behavior.
Report load fractions and Switch-style balance loss per loop; the trainer
must define its coefficient. Logits predict the next token, with targets shifted
externally. Explicit resets do not themselves mask cross-document targets.

## Scope and limitations

This reference allocates full logits and uses Python sequence and expert loops.
It is a numerical oracle, not a throughput benchmark. No parallel delta kernel,
adaptive halting, separate plastic optimizer, growth, checkpoint migration,
trainer, tokenizer, or corpus is implemented in this commit.
Plastic parameterization alone is not proof of continual learning.

Next: parallel block recurrence with forward/backward parity; sparse routing
profiling; independent plastic updates; transactional expert/rank/stage growth
with preservation of old outputs and optimizer state; approved data engine.

References for mechanisms, not evidence of combined RINA performance:
- Gated DeltaNet: https://arxiv.org/abs/2412.06464
- Switch Transformers: https://arxiv.org/abs/2101.03961
- Mixture-of-Recursions: https://arxiv.org/abs/2507.10524
- Net2Net: https://arxiv.org/abs/1511.05641
- Lifelong-MoE: https://proceedings.mlr.press/v202/chen23aq.html
