"""Phase 22 Step 3 - candidate feature groups A-E (D34). Every value at origin t uses weeks 1..t only
(column slice [:t]); totals use the frozen input-filled series YF; intermittency uses observed Y (missing = unknown)."""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUPS = {
    "A_store": ["st_mean13", "st_mean52", "st_ratio_4_13"],
    "B_chain_category": ["cc_mean4", "cc_mean13", "cc_mean52", "cc_ratio_4_13"],
    "C_share": ["share_store13", "share_store52", "share_change_13_52", "share_chaincat13"],
    "D_level_trend_vol": ["s_mean26", "s_mean52", "s_ratio_4_13", "s_ratio_13_52", "s_cv26"],
    "E_intermittency": ["zero_share52", "adi52", "weeks_since_pos", "max_zero_run52"],
}


def _wmean(M, t, w):
    a = M[:, max(0, t - w):t]
    with np.errstate(all="ignore"):
        return np.nanmean(a, axis=1)


def _wsum(M, t, w):
    return np.nansum(M[:, max(0, t - w):t], axis=1)


def features_at(Y, YF, store_idx, cat_idx, t):
    """Feature vectors for all series at origin t (data weeks 1..t). Y, YF: n x weeks arrays (may be truncated at t)."""
    Yt, F = Y[:, :t], np.nan_to_num(YF[:, :t])               # leading not-yet-started weeks count as 0 in totals
    ns, nc = store_idx.max() + 1, cat_idx.max() + 1
    ST = np.zeros((ns, t)); np.add.at(ST, store_idx, F)
    CC = np.zeros((nc, t)); np.add.at(CC, cat_idx, F)
    out = {}
    s4, s13, s52 = _wmean(ST, t, 4), _wmean(ST, t, 13), _wmean(ST, t, 52)
    out["st_mean13"], out["st_mean52"], out["st_ratio_4_13"] = s13[store_idx], s52[store_idx], (s4 / np.maximum(s13, 1e-9))[store_idx]
    c4, c13, c52 = _wmean(CC, t, 4), _wmean(CC, t, 13), _wmean(CC, t, 52)
    out["cc_mean4"], out["cc_mean13"], out["cc_mean52"] = c4[cat_idx], c13[cat_idx], c52[cat_idx]
    out["cc_ratio_4_13"] = (c4 / np.maximum(c13, 1e-9))[cat_idx]
    ser13, ser52 = _wsum(F, t, 13), _wsum(F, t, 52)
    sh13 = ser13 / np.maximum(_wsum(ST, t, 13)[store_idx], 1e-9)
    sh52 = ser52 / np.maximum(_wsum(ST, t, 52)[store_idx], 1e-9)
    out["share_store13"], out["share_store52"] = sh13, sh52
    out["share_change_13_52"] = sh13 / np.maximum(sh52, 1e-9)
    out["share_chaincat13"] = ser13 / np.maximum(_wsum(CC, t, 13)[cat_idx], 1e-9)
    m4, m13, m26, m52 = (_wmean(F, t, w) for w in (4, 13, 26, 52))
    out["s_mean26"], out["s_mean52"] = m26, m52
    out["s_ratio_4_13"], out["s_ratio_13_52"] = m4 / np.maximum(m13, 1e-9), m13 / np.maximum(m52, 1e-9)
    a26 = F[:, max(0, t - 26):t]
    out["s_cv26"] = a26.std(1) / np.maximum(a26.mean(1), 1e-9)
    w = Yt[:, max(0, t - 52):t]
    obs = ~np.isnan(w)
    nobs = obs.sum(1)
    pos = (w > 0) & obs
    zer = (w == 0) & obs
    out["zero_share52"] = zer.sum(1) / np.maximum(nobs, 1)
    out["adi52"] = nobs / np.maximum(pos.sum(1), 1)
    last_pos = np.where(pos.any(1), w.shape[1] - 1 - np.argmax(pos[:, ::-1], axis=1), -1)
    out["weeks_since_pos"] = np.where(last_pos >= 0, w.shape[1] - 1 - last_pos, 52).astype(float)
    mz = np.zeros(len(w))
    run = np.zeros(len(w))
    for j in range(w.shape[1]):                               # longest run of observed zeros (missing breaks nothing, adds nothing)
        run = np.where(zer[:, j], run + 1, np.where(pos[:, j], 0, run))
        mz = np.maximum(mz, run)
    out["max_zero_run52"] = mz
    return out


def feature_table(D, origins) -> pd.DataFrame:
    k = D["keys"].sort_values("sid")
    store_idx = pd.factorize(k.store_id.astype(str), sort=True)[0]
    cat_idx = pd.factorize(k.category_id.astype(str), sort=True)[0]
    rows = []
    for t in origins:
        f = features_at(D["Y"], D["YF"], store_idx, cat_idx, t)
        rows.append(pd.DataFrame({"sid": k.sid.to_numpy(), "origin": t, **f}))
    return pd.concat(rows, ignore_index=True)


def leakage_test(D, origins=(30, 60, 89, 101, 113, 124), seed=0):
    """Features at origin t must be identical when (a) all data after t is removed and (b) data after t is randomly altered."""
    from src.models.common import input_fill
    k = D["keys"].sort_values("sid")
    si = pd.factorize(k.store_id.astype(str), sort=True)[0]
    ci = pd.factorize(k.category_id.astype(str), sort=True)[0]
    rng = np.random.default_rng(seed)
    res = []
    for t in origins:
        full = features_at(D["Y"], D["YF"], si, ci, t)
        Yc = D["Y"][:, :t]
        trunc = features_at(Yc, input_fill(Yc), si, ci, t)
        Y2 = D["Y"].copy()
        Y2[:, t:] = rng.poisson(20, Y2[:, t:].shape)
        alt = features_at(Y2, input_fill(Y2), si, ci, t)
        same_trunc = all(np.allclose(full[c], trunc[c], equal_nan=True) for c in full)
        same_alt = all(np.allclose(full[c], alt[c], equal_nan=True) for c in full)
        res.append({"origin": t, "identical_when_future_removed": same_trunc, "identical_when_future_altered": same_alt})
    return pd.DataFrame(res)
