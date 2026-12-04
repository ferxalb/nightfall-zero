"""F3-B1 sampling plan and exposure accounting (pure Python; test-only integers, no corpus data)."""

import pytest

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


def test_choose_updates_respects_realized_exposure_and_refuses_small_corpora():
    new, old = [500] * 20_000, [500] * 5_000  # 10M new supervised positions
    u = mx.choose_updates(new, old, 3)
    cn, _ = mx.cumulative_exposures(mx.plan(len(new), len(old), 1000, 3), new, old)
    assert 500 <= u <= 1000 and cn[u - 1] <= 2.0 * sum(new) and (u == 1000 or cn[u] > 2.0 * sum(new))
    small = [500] * 2_000  # 1M positions: 500 updates would be ~12 passes
    with pytest.raises(mx.ProtocolNotApplicable):
        mx.choose_updates(small, old, 3)


def test_spread_counts_sum_exactly_and_plan_uses_them():
    c = mx.spread_counts(48 * 700, 1200)
    assert sum(c) == 48 * 700 and max(c) - min(c) <= 1 and len(c) == 1200
    p = list(mx.plan(300, 100, 1200, 5, new_counts=c))
    assert [len(n) for n, _ in p] == c and all(len(n) + len(o) == 64 for n, o in p)
    with pytest.raises(ValueError):
        list(mx.plan(10, 10, 3, 1, new_counts=[1, 2]))


def test_match_updates_picks_closest_cumulative_exposure():
    assert mx.match_updates([10, 20, 31, 40], 29) == (3, 31)
    assert mx.match_updates([10, 20, 30], 25) == (2, 20)  # tie -> fewer updates
