"""Unit tests for Phases 9-15: LSSG causality and ETS filtering, model shapes, metrics and inference helpers."""
import numpy as np
import pandas as pd
import torch
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.seasonal import STL

from src.evaluation import inference as inf
from src.models import deep, lssg

rng = np.random.default_rng(0)
y = 10 + np.sin(np.arange(130) * 2 * np.pi / 52) * 3 + rng.normal(0, 1, 130)


def test_ets_filter_reproduces_statsmodels():
    S = STL(y[:110], period=52, robust=True).fit().seasonal
    for kind, z in (("AAM", S + 1 - S.min()), ("ANA", S)):
        m = ETSModel(z, error="add", trend="add" if kind == "AAM" else None, seasonal="mul" if kind == "AAM" else "add",
                     seasonal_periods=52, initialization_method="heuristic")
        f = m.fit(disp=False)
        par, ok = lssg._fit_ets((z, 52, kind))
        assert ok
        fc = lssg.ets_filter(z, par, 52, kind, h=12)
        assert np.allclose(fc, f.forecast(12), atol=1e-8)


def test_causal_decomposition_ignores_future():
    yf = y.copy()
    T1, S1 = lssg._decompose_one((yf, 1, np.array([110]), (52,), True))
    yf2 = yf.copy(); yf2[110:] += 100                       # change only weeks after the origin
    T2, S2 = lssg._decompose_one((yf2, 1, np.array([110]), (52,), True))
    assert np.allclose(np.nan_to_num(T1), np.nan_to_num(T2)) and np.allclose(np.nan_to_num(S1), np.nan_to_num(S2))


def test_complete_period_rule():
    assert lssg.first_origin(1, (52,)) == 104 and lssg.first_origin(4, (52,)) == 107
    T, S = lssg._decompose_one((y, 1, np.array([103, 104]), (52,), True))
    assert np.isnan(T[0]).all() and not np.isnan(T[1, :104]).any()


def test_patchtst_13_patches_and_shapes():
    m = deep.PatchTST()
    assert m.n_patches == 13
    b = {"y": torch.randn(4, 52)}
    assert m.patches(b["y"]).shape == (4, 13, 8) and m(b).shape == (4, 12)


def test_quantile_loss_zero_at_truth():
    yv = torch.ones(2, 12)
    pred = torch.ones(2, 12, 3)
    assert deep.quantile_loss(pred, yv, torch.ones(2, 12), [0.1, 0.5, 0.9]).item() == 0


def _toy():
    n = 140 * 31
    a = pd.DataFrame({"store_id": np.repeat(np.arange(140), 31), "target_week": np.tile(np.arange(126, 157), 140),
                      "sid": np.repeat(np.arange(140), 31), "origin": 125, "y": rng.poisson(6, n).astype(float)})
    a["yhat"] = a.y + rng.normal(0, 2, n)
    b = a.copy(); b["yhat"] = a.y + rng.normal(0, 3, n)
    return a, b


def test_bootstrap_and_twoway():
    a, b = _toy()
    r = inf.store_bootstrap(a, b, R=500)
    est = ((a.yhat - a.y).abs().sum() - (b.yhat - b.y).abs().sum()) / a.y.sum()
    assert abs(r["delta"] - est) < 1e-12 and r["ci_lo"] < r["delta"] < r["ci_hi"]
    t = inf.twoway(a, b, r["se_boot"])
    assert t["df_2way"] == 30 and 0.5 < t["reliability_ratio"] < 2


def test_holm_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.array([0.01, 0.04, 0.03, 0.2, 0.002])
    assert np.allclose(inf.holm(p), multipletests(p, method="holm")[1])
