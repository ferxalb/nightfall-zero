"""F3-B1 design: exposure matching and pool disjointness (test-only integers/strings, never corpus data)."""

import pytest

from rina.training import f3b1_design as d


def test_design_matches_actual_supervised_exposure_not_update_counts():
    new = [400 + (i % 7) * 30 for i in range(20_000)]  # unequal supervised counts per row
    old = [490 + (i % 5) * 20 for i in range(6_000)]  # mean 510 like F3-A
    out = d.design(new, old, 20261210, f3a_exposure=64_000 * 510)
    assert out["gates_ok"], out["gates"]
    m = out["matching"]
    assert m["new_pool_exposure_c_mix"] == m["new_pool_exposure_f_spread"]
    assert all(abs(r) <= m["mean_update_exposure"] for r in m["residual_by_arm"].values())
    assert (
        out["arms"]["f-restart"]["phases"][0]["peak_lr"] == 1e-3
        and out["arms"]["f-restart"]["phases"][1]["peak_lr"] == 5e-4
    )
    assert out["arms"]["c-old"]["new_per_batch"] == 0 and out["arms"]["c-mix"]["phases"][0]["peak_lr"] == 5e-4
    assert d.design(new, old, 20261210, 64_000 * 510)["sha256"] == out["sha256"]


def test_design_refuses_small_corpus():
    from rina.training.f3b_mix import ProtocolNotApplicable

    with pytest.raises(ProtocolNotApplicable):
        d.design([500] * 2_000, [500] * 6_000, 1, 32_655_054)


def test_pools_disjoint_detects_identity_hash_and_near_duplicates():
    pytest.importorskip("numpy")
    words = lambda k, n=120: " ".join(f"w{k}x{i}" for i in range(n))  # noqa: E731
    old = [{"document_id": "o1", "text": words(1)}, {"document_id": "o2", "text": words(2)}]
    new = [{"document_id": "n1", "text": words(3)}]
    assert d.prove_pools_disjoint(old, new)["ok"]
    with pytest.raises(ValueError):
        d.prove_pools_disjoint(old, [{"document_id": "o1", "text": words(9)}])
    with pytest.raises(ValueError):
        d.prove_pools_disjoint(old, [{"document_id": "n2", "text": words(1)}])
    with pytest.raises(ValueError):
        d.prove_pools_disjoint(old, [{"document_id": "n3", "text": words(1) + " extra"}])


def test_arm_configs_bind_checkpoint_and_phases():
    new = [450] * 20_000
    old = [510] * 6_000
    out = d.design(new, old, 20261210, 64_000 * 510)
    base = {k: 1 for k in ("accumulation", "balance_coef", "batch_size", "betas", "clip_norm", "device", "eps", "foundation", "hourly_rate_usd", "init_seed", "data_seed", "kind", "loss_impl", "model", "precision", "router_diag_every", "router_diag_until", "target_parameters", "tf32", "variant", "weight_decay")}  # fmt: skip
    base["init_seed"] = 20261210
    rec = {"checkpoint_sha256": "a" * 64, "validation_ce_at_1000": 5.2}
    c = d.arm_config(base, out, "c-mix", rec, "b" * 64)
    assert (
        c["init"] == "f3a-checkpoint"
        and c["init_checkpoint_sha256"] == "a" * 64
        and c["prior_lineage_exposures"] == 64_000 * 510
    )
    f = d.arm_config(base, out, "f-restart", None, "b" * 64)
    assert (
        f["init"] == "random"
        and "init_checkpoint_sha256" not in f
        and len(f["phases"]) == 2
        and f["prior_lineage_exposures"] == 0
    )
    with pytest.raises(ValueError):
        d.arm_config(base, out, "c-old", None, None)
