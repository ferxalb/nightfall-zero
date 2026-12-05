"""Exact analytical accounting for the RiNA Genesis 27M Foundation target.

The reported parameter count follows the modules in ``rina.architecture.foundation``.
MAC estimates count the linear projections, tied vocabulary head, and explicit
Gated DeltaNet recurrence; pointwise operations, normalization, dispatch, and
kernel overhead are excluded. Run under the locked Linux environment to include
the instantiated ``sum(p.numel())`` cross-check.
"""

from __future__ import annotations

import argparse
import json

from rina.architecture.config import FoundationConfig


def account(cfg: FoundationConfig) -> dict:
    w, h, e, m, r, loops, vocab = (
        cfg.width,
        cfg.heads,
        cfg.experts,
        cfg.hidden,
        cfg.rank,
        cfg.loops,
        cfg.vocab,
    )
    dh = w // h
    parts = {
        "tied_embedding_and_lm_head": vocab * w,
        "temporal_qkv": 3 * w * w,
        "temporal_gates": w * (2 * h) + 2 * h,
        "temporal_output": w * w,
        "expert_swiglu_bank": e * 3 * w * m,
        "expert_plastic_bank": e * 2 * w * r,
        "router": w * e,
        "three_rmsnorm_scales": 3 * w,
        "loop_depth_embeddings": loops * w,
    }
    total = sum(parts.values())
    per_expert = 3 * w * m + 2 * w * r
    shared = total - e * per_expert

    recurrent_macs_per_token_per_loop = 4 * h * dh * dh
    temporal_macs_per_token_per_loop = 4 * w * w + 2 * h * w + recurrent_macs_per_token_per_loop
    router_macs_per_token_per_loop = w * e
    selected_expert_macs_per_token_per_loop = 3 * w * m
    tied_head_macs = vocab * w
    forward_macs = (
        loops
        * (temporal_macs_per_token_per_loop + router_macs_per_token_per_loop + selected_expert_macs_per_token_per_loop)
        + tied_head_macs
    )

    half_lives = [8.0 * 64.0 ** (i / max(1, h - 1)) for i in range(h)]
    parameter_bytes = total * 4
    optimizer_training_floor = total * 4 * 4  # FP32 parameter + grad + Adam first/second moments.
    state_elements_per_sequence = cfg.depth_states * h * dh * dh
    state_bytes_per_sequence = state_elements_per_sequence * 4  # FP32 recurrent state.
    logits_bytes_per_sequence = cfg.train_seq_len * vocab * 4  # FP32 logits before loss reduction.
    return {
        "model": cfg.to_dict(),
        "parameters": {
            **parts,
            "total": total,
            "per_expert": per_expert,
            "shared_outside_experts": shared,
            "active_parameter_uses_per_token": shared + loops * per_expert,
            "active_unique_parameters_per_token_min_if_same_expert_both_loops": shared + per_expert,
            "active_unique_parameters_per_token_max": shared + loops * per_expert,
            "expected_unique_if_uniform_independent_routing": shared + e * (1 - (1 - 1 / e) ** loops) * per_expert,
        },
        "compute": {
            "recurrent_macs_per_token_per_loop": recurrent_macs_per_token_per_loop,
            "temporal_projection_and_recurrence_macs_per_token_per_loop": temporal_macs_per_token_per_loop,
            "router_macs_per_token_per_loop": router_macs_per_token_per_loop,
            "selected_expert_macs_per_token_per_loop": selected_expert_macs_per_token_per_loop,
            "tied_vocabulary_head_macs_per_token": tied_head_macs,
            "forward_macs_per_token": forward_macs,
            "approx_training_flops_per_token_6x_macs": 6 * forward_macs,
            "approx_training_petaflops_per_100m_tokens": 600_000_000 * forward_macs / 1e15,
            "approx_training_petaflops_per_500m_tokens": 3_000_000_000 * forward_macs / 1e15,
        },
        "memory": {
            "fp32_parameter_bytes": parameter_bytes,
            "fp32_parameter_mib": parameter_bytes / (1024**2),
            "fp32_adam_parameter_grad_moments_lower_bound_bytes": optimizer_training_floor,
            "fp32_adam_parameter_grad_moments_lower_bound_mib": optimizer_training_floor / (1024**2),
            "fp32_recurrent_state_elements_per_sequence": state_elements_per_sequence,
            "fp32_recurrent_state_bytes_per_sequence": state_bytes_per_sequence,
            "fp32_recurrent_state_kib_per_sequence": state_bytes_per_sequence / 1024,
            "fp32_logits_bytes_per_sequence_at_train_seq_len": logits_bytes_per_sequence,
            "fp32_logits_mib_per_sequence_at_train_seq_len": logits_bytes_per_sequence / (1024**2),
        },
        "initialization": {
            "embedding_std": cfg.embed_std,
            "gate_init": cfg.gate_init,
            "alpha_half_lives_tokens": half_lives,
            "alpha_range": sorted([2 ** (-1 / max(half_lives)), 2 ** (-1 / min(half_lives))]),
            "beta_initial": 0.5 if cfg.gate_init == "multiscale" else None,
            "expected_top1_assignments_per_expert_under_uniform_routing": 1 / e,
            "expected_routing_is_not_an_observed_utilization_measure": True,
        },
        "limitations": [
            "Activation peak memory and actual tokens/second require a bounded A100-80GB profile.",
            "The 6x-MAC training FLOP figure is a planning approximation, not a measured kernel count.",
            "Expert utilization and initialization loss require a measured forward pass on the pinned runtime.",
            "Recurrent-state scalars are not equivalent to an attention context window or a guaranteed "
            "recall capacity.",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/models/genesis-27m.yaml")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    cfg = FoundationConfig.from_yaml(args.config)
    result = account(cfg)
    try:
        import torch

        from rina.architecture.foundation import Foundation

        model = Foundation(cfg)
        result["instantiated_parameters"] = sum(p.numel() for p in model.parameters())
        result["instantiated_matches_analytic"] = result["instantiated_parameters"] == result["parameters"]["total"]
        result["runtime"] = {"torch": torch.__version__, "device": "cpu"}
    except ImportError:
        result["instantiated_parameters"] = None
        result["instantiated_matches_analytic"] = None
        result["runtime"] = {"torch": "unavailable; Linux instantiation gate remains"}
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
