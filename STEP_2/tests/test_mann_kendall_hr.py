"""Mann-Kendall S, tie-corrected Var(S), Hamed-Rao correction and Sen slope (frozen 5.4)."""
import math

import numpy as np
from scipy.stats import norm, theilslopes

from src.analysis.product_patterns import bh, mk_hamed_rao


def test_s_and_variance_no_ties():
    x = np.arange(10, dtype=float)
    r = mk_hamed_rao(x)
    assert r["S"] == 45
    assert r["var_S"] == 10 * 9 * 25 / 18


def test_variance_with_ties():
    x = np.array([1, 1, 2, 2, 2, 3, 4, 5, 5, 6], dtype=float)
    n = 10
    ties = [2, 3, 2]
    expected = (n * (n - 1) * (2 * n + 5) - sum(t * (t - 1) * (2 * t + 5) for t in ties)) / 18
    r = mk_hamed_rao(x)
    assert abs(r["var_S"] - expected) < 1e-12
    s = sum(np.sign(x[j] - x[i]) for i in range(n) for j in range(i + 1, n))
    assert r["S"] == s


def test_no_significant_lag_gives_original_mk():
    rng = np.random.default_rng(0)
    found = 0
    for _ in range(200):
        x = rng.poisson(5, 27).astype(float)
        r = mk_hamed_rao(x)
        if r["n_sig_lags"] == 0:
            found += 1
            assert r["n_over_nstar_raw"] == 1.0 and r["n_over_nstar_used"] == 1.0
            z = (r["S"] - np.sign(r["S"])) / math.sqrt(r["var_S"])
            assert abs(r["Z"] - z) < 1e-12
            assert abs(r["p"] - 2 * (1 - norm.cdf(abs(z)))) < 1e-12
    assert found > 10


def test_sen_slope_matches_scipy_with_gaps():
    rng = np.random.default_rng(3)
    for _ in range(50):
        t = np.sort(rng.choice(27, 22, replace=False)).astype(float)
        x = rng.poisson(8, 22) - 0.1 * t
        assert abs(mk_hamed_rao(x, t)["sen_slope"] - theilslopes(x, t)[0]) < 1e-12


def test_hamed_rao_ratio_formula():
    rng = np.random.default_rng(7)
    x = np.cumsum(rng.normal(size=27))          # strongly autocorrelated
    r = mk_hamed_rao(x)
    assert r["n_sig_lags"] >= 1 and r["n_over_nstar_raw"] > 1.0
    assert r["n_over_nstar_used"] == r["n_over_nstar_raw"]          # inflation is kept unchanged (D22)
    assert abs(r["Z"] - (r["S"] - np.sign(r["S"])) / math.sqrt(r["var_S"] * r["n_over_nstar_raw"])) < 1e-12


def test_bh_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(5)
    p = rng.random(500) ** 3
    p[::37] = np.nan
    q = bh(p)
    ok = ~np.isnan(p)
    assert np.allclose(q[ok], multipletests(p[ok], method="fdr_bh")[1])
    assert np.isnan(q[~ok]).all()


def test_d22_floor_never_shrinks_variance():
    """D22: n/n*_used = max(1, n/n*_raw). A strongly alternating series has negative lag-1 rank autocorrelation, so the
    raw factor is < 1 (it would shrink Var(S)); the factor used must be exactly 1 and Z must equal the uncorrected Z."""
    x = np.array([10, 0] * 13 + [10], dtype=float) + np.linspace(0, -3, 27)
    r = mk_hamed_rao(x)
    assert r["n_over_nstar_raw"] < 1.0
    assert r["n_over_nstar_used"] == 1.0
    z0 = (r["S"] - np.sign(r["S"])) / math.sqrt(r["var_S"])
    assert abs(r["Z"] - z0) < 1e-12 and not np.isnan(r["p"])
    rng = np.random.default_rng(11)
    for _ in range(300):
        rr = mk_hamed_rao(rng.poisson(3, 27).astype(float))
        assert rr["n_over_nstar_used"] == max(1.0, rr["n_over_nstar_raw"])
        assert rr["n_over_nstar_used"] >= 1.0 and not np.isnan(rr["p"])
        assert abs(rr["Z"] - (rr["S"] - np.sign(rr["S"])) / math.sqrt(rr["var_S"] * rr["n_over_nstar_used"])) < 1e-12
