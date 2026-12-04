# ruff: noqa: E501
"""F3-B1 experiment design: pool disjointness proof, arm plans and exposure matching (pure Python; the proof needs NumPy only through ``rina.data.scale.audit``).

Protocol: research/f3b1/protocol.md. Nothing here trains, reads a snapshot by itself, or approves data: it turns the ACTUAL per-row supervised counts of the
two pools and the F3-A lineage exposure into per-arm update counts, per-update new/old row counts, expected exposures and the pre-registered gates.
"""

from __future__ import annotations

import hashlib
import json

from rina.training import f3b_mix as mx

DESIGN_ID = "f3b1-design-v1"
CONTINUATION = {"peak_lr": 5e-4, "warmup": 50, "min_lr_ratio": 0.1}
FRESH = {"peak_lr": 1e-3, "warmup": 50, "min_lr_ratio": 0.1}  # the F3-A schedule
HIST_UPDATES = 1000  # F3-A phase length
MATCH_TOLERANCE = (
    1.0  # a matched arm may differ from its target by at most this many mean updates' worth of supervised exposure
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prove_pools_disjoint(old_docs: list[dict], new_docs: list[dict], threshold: float = 0.8) -> dict:
    """Disjointness of the F3-A corpus (ALL splits) and the new F3-B documents (ALL splits): document identity, exact content hash (curated text SHA-256 and
    the recorded ``curated_sha256`` when present), normalised duplicates and near duplicates (exact word-5-shingle Jaccard >= threshold among LSH candidates).
    Raises ``ValueError`` listing the violations; returns the report that is bound into the run manifest."""
    from rina.data.scale.audit import audit_rows

    old_ids, new_ids = {d["document_id"] for d in old_docs}, {d["document_id"] for d in new_docs}
    old_hashes = {_sha(d["text"]) for d in old_docs} | {
        d["curated_sha256"] for d in old_docs if d.get("curated_sha256")
    }
    new_hashes = {_sha(d["text"]) for d in new_docs} | {
        d["curated_sha256"] for d in new_docs if d.get("curated_sha256")
    }
    rows = [{"document_id": f"old::{d['document_id']}", "split": "old", "text": d["text"]} for d in old_docs]
    rows += [{"document_id": f"new::{d['document_id']}", "split": "new", "text": d["text"]} for d in new_docs]
    audit = audit_rows(rows, threshold)
    report = {
        "old_documents": len(old_docs), "new_documents": len(new_docs), "document_id_overlap": sorted(old_ids & new_ids),
        "content_hash_overlap": len(old_hashes & new_hashes), "normalised_duplicate_pairs": audit["exact_cross_split_pairs"],
        "near_duplicate_pairs": audit["near_pairs_cross_split"], "threshold": threshold, "lsh": audit["lsh"],
        "candidates_verified": audit["candidates_verified"], "oversize_buckets": audit["oversize_buckets"],
    }  # fmt: skip
    report["ok"] = not (
        report["document_id_overlap"]
        or report["content_hash_overlap"]
        or report["normalised_duplicate_pairs"]
        or report["near_duplicate_pairs"]
    )
    report["note"] = (
        "LSH recall below Jaccard ~0.6 is not guaranteed; this is the registered duplicate audit, not a proof of zero semantic overlap"
    )
    if not report["ok"]:
        raise ValueError(
            "pools are not disjoint: "
            + json.dumps(
                {
                    k: report[k]
                    for k in (
                        "document_id_overlap",
                        "content_hash_overlap",
                        "normalised_duplicate_pairs",
                        "near_duplicate_pairs",
                    )
                }
            )[:2000]
        )
    return report


def _arm(name, init, phases, updates, plan_kind, seed, new_sup, old_sup, new_counts, new_per_batch, batch, prior):
    plan = mx.plan(len(new_sup), len(old_sup), updates, seed, batch, new_per_batch, new_counts)
    return {
        "arm": name, "init": init, "phases": phases, "updates": updates, "plan_kind": plan_kind, "new_per_batch": new_per_batch,
        "new_counts": new_counts, "plan_sha256": mx.plan_sha256(len(new_sup), len(old_sup), updates, seed, batch, new_per_batch, new_counts),
        "expected_exposure": mx.account(plan, new_sup, old_sup, prior_lineage_exposures=prior),
    }  # fmt: skip


def design(
    new_sup: list[int],
    old_sup: list[int],
    seed: int,
    f3a_exposure: int,
    max_new_passes: float = 2.0,
    cap: int = 1000,
    floor: int = 500,
    batch: int = 64,
    new_per_batch: int = 48,
) -> dict:
    """Arms of one seed with exposure matched in ACTUAL supervised positions. ``f3a_exposure`` = the seed's F3-A supervised exposure (analysis.json)."""
    u = mx.choose_updates(new_sup, old_sup, seed, max_new_passes, cap, floor, batch, new_per_batch)
    cont = {**CONTINUATION, "updates": u}
    c_mix = _arm(
        "c-mix", "f3a-checkpoint", [cont], u, "mix", seed, new_sup, old_sup, None, new_per_batch, batch, f3a_exposure
    )
    e_cont = c_mix["expected_exposure"]["supervised_exposures_total"]
    # C-old: old pool only, matched to the continuation's total exposure
    cum_old = mx.cumulative_exposures(mx.plan(len(new_sup), len(old_sup), 2 * cap, seed, batch, 0), new_sup, old_sup)
    u_old, e_old = mx.match_updates([a + b for a, b in zip(*cum_old, strict=True)], e_cont)
    c_old = _arm(
        "c-old",
        "f3a-checkpoint",
        [{**CONTINUATION, "updates": u_old}],
        u_old,
        "old",
        seed,
        new_sup,
        old_sup,
        None,
        0,
        batch,
        f3a_exposure,
    )
    # F-short: random init, identical plan/schedule to c-mix (isolates what the F3-A phase contributed)
    f_short = {
        **c_mix,
        "arm": "f-short",
        "init": "random",
        "expected_exposure": {**c_mix["expected_exposure"], "lineage_cumulative_exposures": e_cont},
    }
    # Fresh arms: lineage exposure target = F3-A + continuation; the new pool keeps EXACTLY the continuation's new rows (same cursor stream), spread over the run
    target, total_new_rows = f3a_exposure + e_cont, new_per_batch * u

    def resid(t: int) -> tuple[int, list[int]]:
        counts_t = mx.spread_counts(total_new_rows, t)
        cn, co = mx.cumulative_exposures(
            mx.plan(len(new_sup), len(old_sup), t, seed, batch, 0, counts_t), new_sup, old_sup
        )
        return cn[-1] + co[-1] - target, counts_t

    lo, hi = (
        max(HIST_UPDATES + 1, -(-total_new_rows // batch)),
        HIST_UPDATES + 3 * u + 200,
    )  # exposure is non-decreasing in t: bisect, then take the closer neighbour
    while lo < hi:
        mid = (lo + hi) // 2
        if resid(mid)[0] < 0:
            lo = mid + 1
        else:
            hi = mid
    cands = [(abs(resid(t)[0]), t) for t in (lo - 1, lo) if t > HIST_UPDATES]
    t_long = min(cands)[1]
    counts = resid(t_long)[1]
    f_spread = _arm(
        "f-spread",
        "random",
        [{**FRESH, "updates": t_long}],
        t_long,
        "spread",
        seed,
        new_sup,
        old_sup,
        counts,
        0,
        batch,
        0,
    )
    f_restart = {
        **f_spread,
        "arm": "f-restart",
        "phases": [{**FRESH, "updates": HIST_UPDATES}, {**CONTINUATION, "updates": t_long - HIST_UPDATES}],
    }
    arms = {a["arm"]: a for a in (c_mix, c_old, f_short, f_spread, f_restart)}
    mean_update = e_cont / u
    ex = {k: a["expected_exposure"] for k, a in arms.items()}
    lineage = {k: ex[k]["lineage_cumulative_exposures"] for k in ("c-mix", "c-old", "f-spread", "f-restart")}
    matching = {
        "target_lineage_exposure": target, "lineage_exposure_by_arm": lineage, "residual_by_arm": {k: v - target for k, v in lineage.items()},
        "continuation_exposure_c_mix": e_cont, "continuation_exposure_c_old": e_old - 0, "mean_update_exposure": mean_update,
        "new_pool_exposure_c_mix": ex["c-mix"]["supervised_exposures_new"], "new_pool_exposure_f_spread": ex["f-spread"]["supervised_exposures_new"],
        "old_pool_exposure_total_c_mix": f3a_exposure + ex["c-mix"]["supervised_exposures_old"], "old_pool_exposure_f_spread": ex["f-spread"]["supervised_exposures_old"],
    }  # fmt: skip
    gates = {
        "new_passes_within_bound": ex["c-mix"]["passes_over_new_pool"] <= max_new_passes,
        "fresh_arms_same_new_rows_as_c_mix": ex["f-spread"]["unique_new_positions_seen"] <= ex["c-mix"]["new_pool_unique_positions"] and matching["new_pool_exposure_c_mix"] == matching["new_pool_exposure_f_spread"],
        "lineage_exposure_matched_within_tolerance": all(abs(r) <= MATCH_TOLERANCE * mean_update for r in matching["residual_by_arm"].values()),
        "old_pool_exposure_matched_within_tolerance": abs(matching["old_pool_exposure_total_c_mix"] - matching["old_pool_exposure_f_spread"]) <= MATCH_TOLERANCE * mean_update,
        "c_old_has_no_new_rows": ex["c-old"]["supervised_exposures_new"] == 0,
    }  # fmt: skip
    out = {
        "design_id": DESIGN_ID,
        "seed": seed,
        "f3a_exposure": f3a_exposure,
        "updates_continuation": u,
        "arms": arms,
        "matching": matching,
        "gates": gates,
        "gates_ok": all(gates.values()),
    }
    out["sha256"] = _sha(json.dumps(out, sort_keys=True))
    return out


def arm_config(base: dict, d: dict, arm: str, f3a_record: dict | None, disjointness_sha256: str | None) -> dict:
    """Complete runnable config of one arm of one seed from the F3-A config ``base`` (optimizer fields, model, seeds) and the design ``d``.
    ``f3a_record``: the seed's F3-A checkpoint SHA-256 and final validation CE (required for checkpoint-initialised arms)."""
    a = d["arms"][arm]
    keep = ("accumulation", "balance_coef", "batch_size", "betas", "clip_norm", "device", "eps", "foundation", "hourly_rate_usd", "init_seed", "data_seed", "kind", "loss_impl", "model", "precision", "router_diag_every", "router_diag_until", "target_parameters", "tf32", "variant", "weight_decay")  # fmt: skip
    cfg = {k: base[k] for k in keep}
    seconds = int(
        800 * a["updates"] / 1000
    )  # F3-A guard (800 s per 1,000 updates) scaled to the arm length; measured 139-189 s
    cfg |= {
        "name": f"f3b1-{arm}-s{base['init_seed']}", "arm": arm, "init": a["init"], "phases": a["phases"], "updates": a["updates"], "new_per_batch": a["new_per_batch"],
        "new_counts": a["new_counts"], "plan_sha256": a["plan_sha256"], "expected_exposure": a["expected_exposure"],
        "prior_lineage_exposures": d["f3a_exposure"] if a["init"] == "f3a-checkpoint" else 0,
        "lr": a["phases"][0]["peak_lr"], "router_lr": a["phases"][0]["peak_lr"], "max_seconds": seconds,
        "max_cost_usd": round(base["hourly_rate_usd"] * seconds / 3600 + 0.01, 2), "pool_disjointness_sha256": disjointness_sha256, "design_sha256": d["sha256"],
    }  # fmt: skip
    if a["init"] == "f3a-checkpoint":
        if not f3a_record:
            raise ValueError("a checkpoint-initialised arm needs the F3-A checkpoint record")
        cfg |= {
            "init_checkpoint_sha256": f3a_record["checkpoint_sha256"],
            "recorded_f3a_final_ce": f3a_record["validation_ce_at_1000"],
        }
    return cfg
