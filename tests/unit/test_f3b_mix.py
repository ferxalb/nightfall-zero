"""F3-B1 sampling plan and exposure accounting (pure Python; test-only integers, no corpus data)."""

from rina.training import f3b_mix as mx


def test_plan_is_deterministic_composition_fixed_and_pool_epochs_have_no_repeats():
    a = list(mx.plan(100, 40, 30, seed=7))
    assert a == list(mx.plan(100, 40, 30, seed=7)) and a != list(mx.plan(100, 40, 30, seed=8))
    assert all(len(n) == 48 and len(o) == 16 for n, o in a)
    new_stream = [i for n, _ in a for i in n]  # 1440 draws = 14.4 epochs of 100 rows
    for e in range(14):
        assert sorted(new_stream[e * 100 : (e + 1) * 100]) == list(range(100))
    assert mx.plan_sha256(100, 40, 30, 7) == mx.plan_sha256(100, 40, 30, 7)


def test_old_only_arm_and_accounting_never_count_repeats_as_unique():
    p = list(mx.plan(10, 20, 5, seed=1, new_per_batch=0))
    assert all(n == [] and len(o) == 64 for n, o in p)
    acc = mx.account(p, [3] * 10, [2] * 20, prior_lineage_exposures=1000)
    assert acc["supervised_exposures_new"] == 0 and acc["supervised_exposures_old"] == 5 * 64 * 2
    assert acc["unique_old_positions_seen"] == 40 and acc["repeated_old_exposures"] == 640 - 40
    assert acc["lineage_cumulative_exposures"] == 1000 + 640 and abs(acc["passes_over_old_pool"] - 16.0) < 1e-12


def test_updates_for_new_passes_bounds():
    assert mx.updates_for_new_passes(8_000_000, 48, 512, 2.0) == 651
    assert mx.updates_for_new_passes(100_000_000, 48, 512, 2.0) == 1000
    assert mx.updates_for_new_passes(1_000_000, 48, 512, 2.0) == 500
