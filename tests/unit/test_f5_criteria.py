"""F5 decision rules (src/rina/training/f5_criteria.py): exact t(df=2), paired tests, Holm, and the corrected equivalence rule."""

import math

import pytest

from rina.training import f5_criteria as c


def test_t_quantiles_are_exact_for_df2():
    assert c.t_quantile_df2(0.95) == pytest.approx(2.919986, abs=1e-6)
    assert c.t_quantile_df2(0.975) == pytest.approx(4.302653, abs=1e-6)
    assert c.t_quantile_df2(1 - 0.05 / 3) == pytest.approx(5.339, abs=1e-3)
    for p in (0.6, 0.9, 0.95, 0.99):
        assert c.t_sf_df2(c.t_quantile_df2(p)) == pytest.approx(1 - p, abs=1e-12)


def test_equivalence_gets_harder_with_noise_not_easier():
    """The withdrawn rule |m| <= max(0.01, 2 s) called a noisy null 'equivalent'; TOST does not."""
    ref = [3.0, 3.0, 3.0]
    tight = c.paired([3.001, 2.999, 3.0005], ref)
    noisy = c.paired([3.05, 2.95, 3.0], ref)
    assert c.verdict("equivalence", c.test("equivalence", tight)["p"] <= c.ALPHA, True, tight) == "equivalent"
    assert c.test("equivalence", noisy)["p"] > c.ALPHA
    assert abs(noisy["mean"]) <= max(0.01, 2 * noisy["sd"])  # the old rule would have accepted it


def test_superiority_needs_significance_and_practical_size():
    ref = [3.0, 3.1, 2.9]
    tiny = c.paired([2.996, 3.096, 2.896], ref)  # consistent but only 0.004 nats
    real = c.paired([2.95, 3.04, 2.86], ref)
    assert c.test("superiority", tiny)["practical"] is False
    t = c.test("superiority", real)
    assert t["practical"] and t["p"] < c.ALPHA


def test_holm_and_judge_shape():
    assert c.holm([0.01, 0.04, 0.03]) == [True, False, False]
    assert c.holm([0.001, 0.02, 0.04]) == [True, True, True]
    base = {a: [3.0, 3.1, 2.9] for a in ("Thin-128", "F1", "HiNorm-128")}
    ce = {
        **base,
        "UT-128/384": [2.9, 3.0, 2.81],
        "UT-128/384-SEI-r32": [2.902, 3.001, 2.812],
        "EC-256/512": [3.01, 3.1, 2.9],
    }
    out = c.judge(ce)
    v = {r["name"][:2]: r["verdict"] for r in out["confirmatory"]}
    assert v["C1"] == "supported" and v["C2"] == "non-inferior" and v["C3"] == "inconclusive"
    assert len(out["exploratory"]) == len(c.EXPLORATORY)
    with pytest.raises(ValueError):
        c.paired([1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        c.paired([1.0, math.nan, 2.0], [1.0, 1.0, 1.0])
    assert len(c.thresholds_digest()) == 64
