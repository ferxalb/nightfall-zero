# Experiment roadmap (proposed, not scheduled)

Gate A (data): register & review real sources → freeze RFC-001 → independent validation of splits/contamination. Gate B: tokenizer on train split only. Gate C: profile the canonical Foundation (`research/architecture.md`) on the real `A100-80GB` (owner-authorized plan). Gate D: baselines (small Transformer, fixed recurrent, sequential, replay), ≥3 paired seeds. Only then evaluate H1–H3. No training before A–C.
**F1 closed 2026-12-02** (FP32 validated; BF16 deferred; evidence `research/foundation/validation-plan.md` §9–§12). Next: real corpus → tokenizer → first training run. Open: the owner must confirm the reference list (see `research/evidence/registry.md`). F1 implementation order: `research/architecture.md` §7.
