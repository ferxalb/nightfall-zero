"""Analytic parameter / multiply-accumulate / state accounting for the canonical Foundation model.

Pure Python (no torch). Numbers are closed-form counts, NOT measurements. The parameter total is
cross-checked against the instantiated model recorded in f1/faithful_results.json (5,575,944).
"""


def accounting(vocab=8192, d=256, heads=4, experts=8, hidden=512, rank=16, loops=2, interleaved=True):
    dh = d // heads
    expert = 3 * d * hidden + 2 * d * rank
    temporal = 3 * d * d + (d * 2 * heads + 2 * heads) + d * d  # qkv, gates(+bias), out
    params = {
        "embedding (tied head)": vocab * d,
        "temporal": temporal,
        "experts": experts * expert,
        "router": d * experts,
        "norms (temporal, loop, final)": 3 * d,
        "depth embeddings": loops * d,
    }
    # per-token forward multiply-accumulates (dense matmuls + state read/write; norms/gates elementwise ignored)
    state_macs = heads * 4 * dh * dh  # S k, outer-product write, S q read, decay: ~4 passes over S (sequential form)
    temporal_macs = 3 * d * d + d * 2 * heads + d * d + state_macs
    passes = loops if interleaved else 1
    macs = {
        "temporal": passes * temporal_macs,
        "router": loops * d * experts,
        "expert (top-1)": loops * (3 * d * hidden + 2 * d * rank),
        "logits (tied head)": vocab * d,
    }
    state_bytes = passes * heads * dh * dh * 4  # FP32 per sequence
    return params, macs, state_bytes


if __name__ == "__main__":
    for inter in (False, True):
        p, m, s = accounting(interleaved=inter)
        print("interleaved" if inter else "single (F0)")
        print("  params total", sum(p.values()), {k: v for k, v in p.items()})
        tot = sum(m.values())
        print("  fwd MAC/token", tot, {k: f"{v} ({100 * v / tot:.1f}%)" for k, v in m.items()})
        print("  train FLOP/token ~ 3 x 2 x MAC =", 6 * tot, "| temporal state bytes/seq", s)
    assert sum(accounting()[0].values()) == 5_575_944  # faithful_results.json (instantiated model)
