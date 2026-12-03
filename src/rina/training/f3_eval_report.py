# ruff: noqa: E501
"""Paired differences across the F3-A checkpoints (stdlib only; no torch). Descriptive, not a hypothesis test.

For every contrast the SAME validation rows and target positions are used in both conditions of one checkpoint, so each
difference is paired within a checkpoint. A checkpoint-level statement ("same sign in 3 of 3") follows the F3-A rule; the
row-cluster bootstrap interval only describes sampling variation of the 1,280-ish validation rows for that checkpoint (rows are
clusters; resamples share one index draw across both conditions). Seeds differ in initialisation and data order only.
"""

from __future__ import annotations

import random
import statistics

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 20261213


def _ce(nll, n, idx):
    total = sum(n[i] for i in idx)
    return sum(nll[i] for i in idx) / total if total else float("nan")


def paired_row_bootstrap(a: dict, b: dict) -> dict:
    """CE(a) - CE(b) with a row-cluster bootstrap 95% interval. ``a``/``b`` carry ``row_nll`` and ``row_n``."""
    rows = len(a["row_nll"])
    if rows != len(b["row_nll"]):
        raise ValueError("conditions are not on the same rows")
    point = _ce(a["row_nll"], a["row_n"], range(rows)) - _ce(b["row_nll"], b["row_n"], range(rows))
    rng = random.Random(BOOTSTRAP_SEED)  # noqa: S311 - reproducible resampling, not security
    draws = sorted(
        _ce(a["row_nll"], a["row_n"], idx) - _ce(b["row_nll"], b["row_n"], idx)
        for idx in ([rng.randrange(rows) for _ in range(rows)] for _ in range(BOOTSTRAP_RESAMPLES))
    )
    return {"diff": point, "ci95": [draws[int(0.025 * (len(draws) - 1))], draws[int(0.975 * (len(draws) - 1))]]}


def _agree(values: list[float]) -> dict:
    nonzero = [v for v in values if v != 0]
    same = len(nonzero) == len(values) and (all(v > 0 for v in values) or all(v < 0 for v in values))
    return {
        "per_seed": values,
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
        "same_sign_all_seeds": same,
        "sign": "+" if same and values[0] > 0 else "-" if same else "mixed",
    }


def contrast(results: dict, left, right) -> dict:
    """``left``/``right``: functions result -> summary dict (with row_nll/row_n and by_domain). Returns paired diffs."""
    seeds = sorted(results)
    overall = {s: paired_row_bootstrap(left(results[s]), right(results[s])) for s in seeds}
    domains = sorted(left(results[seeds[0]])["by_domain"])
    return {
        "overall_ce_diff": _agree([overall[s]["diff"] for s in seeds]) | {"bootstrap_ci95_per_seed": {str(s): overall[s]["ci95"] for s in seeds}},
        "by_domain_ce_diff": {d: _agree([left(results[s])["by_domain"][d]["ce"] - right(results[s])["by_domain"][d]["ce"] for s in seeds]) for d in domains},
    }  # fmt: skip


def paired_report(results: dict) -> dict:
    """``results``: {seed: evaluate_checkpoint output}. Every contrast is (variant - reference), so + means the variant is worse."""
    seeds = sorted(results)
    out: dict = {
        "seeds": seeds,
        "sign_convention": "variant minus reference in nats; positive = variant has higher CE (worse)",
    }
    out["gates_ok"] = {str(s): results[s]["gates_ok"] for s in seeds}
    out["contexts_vs_512"] = {f"{L}-vs-512": contrast(results, lambda r, L=L: r["contexts"][str(L)], lambda r: r["contexts"]["512"]) for L in (8, 32, 128)}  # fmt: skip
    out["ablation_vs_intact"] = {m: contrast(results, lambda r, m=m: r["ablation"][m], lambda r: r["ablation"]["intact"]) for m in ("zero", "shuffle_experts")}  # fmt: skip
    buckets = sorted(results[seeds[0]]["resets"]["buckets"], key=lambda k: int(k.split("-")[0]))
    out["reset_vs_intact_by_distance"] = {
        b: {
            "ce_diff": _agree([results[s]["resets"]["buckets"][b]["reset"]["ce"] - results[s]["resets"]["buckets"][b]["intact"]["ce"] for s in seeds]),
            "targets": results[seeds[0]]["resets"]["buckets"][b]["reset"]["targets"],
        }
        for b in buckets
    }  # fmt: skip
    out["plastic_magnitudes"] = {str(s): results[s]["plastic_magnitudes"]["mean_plastic_b_over_stable"] for s in seeds}
    out["routing"] = {
        str(s): {
            "by_loop": [{k: lp[k] for k in ("loop", "normalized_entropy", "max_load", "min_load", "esa100_flags", "mutual_information_expert_domain_nats", "mutual_information_expert_category_nats", "mean_top1_probability", "plastic_over_stable_output_norm_mean")} for lp in results[s]["routing"]["by_loop"]],  # fmt: skip
            "loop0_to_loop1_same_expert_fraction": results[s]["routing"]["loop0_to_loop1_same_expert_fraction"],
        }
        for s in seeds
    }  # fmt: skip
    out["latency"] = {str(s): {"decode_b1_median_ms": results[s]["latency"]["decode"]["b1"]["median_ms"], "decode_b1_tokens_per_second": results[s]["latency"]["decode"]["b1"]["tokens_per_second_median"], "prefill_b16_t512_tokens_per_second": results[s]["latency"]["prefill"]["b16_t512"]["tokens_per_second"], "recurrent_state_bytes_per_sequence": results[s]["latency"]["recurrent_state_bytes_per_sequence"]} for s in seeds}  # fmt: skip
    out["generation"] = {str(s): {"reproducible": results[s]["generation"]["reproducible_two_runs"], "mean_distinct_bigram_fraction": statistics.fmean(i["distinct_bigram_fraction"] for i in results[s]["generation"]["items"]), "mean_token_agreement_with_validation_continuation": statistics.fmean(i["token_agreement_with_validation_continuation"] for i in results[s]["generation"]["items"])} for s in seeds}  # fmt: skip
    return out
