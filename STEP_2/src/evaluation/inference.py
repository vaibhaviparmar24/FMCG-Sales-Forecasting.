"""Statistical inference (frozen methodology 9.2, 5.4 / V5-C2, R3).

compare(A, B) on set B under the common mask:
  1. store-cluster bootstrap of Delta = WAPE_A - WAPE_B (2,000 resamples of the 140 stores, seed 42): 95% CI, p
  2. two-way (store x target week) cluster test of Delta via psi_r = d_r - Delta*y_r, CGM variance with
     G/(G-1) factors, positive-variance safeguard, t(30); reliability check sqrt(V_store) vs bootstrap SE in [0.8, 1.25]
  3. i.i.d.-series bootstrap CI (robustness only)
  4. descriptive: DM at h = 1 on B1 (chain weekly loss differential, HLN, t30), Ljung-Box lags 1-4, Newey-West lag 3;
     win rate over the 20 origins of B
Holm across the comparisons of each family; evidence grades A/B/C per seed (9.2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.evaluation import metrics as ev

R_BOOT = 2000


def _rows(model, seed, variant="E1", level="store_category"):
    S = ev.scored(model, seed, variant, level).sort_values(["sid", "origin", "h"]).reset_index(drop=True)
    return S[S["mask"]]


def store_bootstrap(a: pd.DataFrame, b: pd.DataFrame, seed=42, R=R_BOOT):
    g = pd.DataFrame({"store": a.store_id.to_numpy(), "ea": (a.yhat - a.y).abs().to_numpy(),
                      "eb": (b.yhat.to_numpy() - a.y.to_numpy()).__abs__(), "y": a.y.to_numpy()}).groupby("store").sum()
    W = np.random.default_rng(seed).multinomial(len(g), np.full(len(g), 1 / len(g)), size=R)
    d = (W @ g.ea.to_numpy() - W @ g.eb.to_numpy()) / (W @ g.y.to_numpy())
    est = (g.ea.sum() - g.eb.sum()) / g.y.sum()
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"delta": est, "ci_lo": np.quantile(d, 0.025), "ci_hi": np.quantile(d, 0.975), "p_boot": min(1.0, p),
            "se_boot": d.std(ddof=1)}


def iid_series_bootstrap(a, b, seed=42, R=R_BOOT):
    g = pd.DataFrame({"s": a.sid.to_numpy(), "ea": (a.yhat - a.y).abs().to_numpy(),
                      "eb": np.abs(b.yhat.to_numpy() - a.y.to_numpy()), "y": a.y.to_numpy()}).groupby("s").sum()
    W = np.random.default_rng(seed).multinomial(len(g), np.full(len(g), 1 / len(g)), size=R)
    d = (W @ g.ea.to_numpy() - W @ g.eb.to_numpy()) / (W @ g.y.to_numpy())
    return {"iid_ci_lo": np.quantile(d, 0.025), "iid_ci_hi": np.quantile(d, 0.975)}


def twoway(a, b, se_boot):
    y = a.y.to_numpy()
    d = np.abs(a.yhat.to_numpy() - y) - np.abs(b.yhat.to_numpy() - y)
    Y = y.sum()
    delta = d.sum() / Y
    psi = d - delta * y
    df = pd.DataFrame({"psi": psi, "store": a.store_id.to_numpy(), "week": a.target_week.to_numpy()})

    def V(keys):
        P = df.groupby(keys).psi.sum().to_numpy()
        G = len(P)
        return G / (G - 1) * (P ** 2).sum() / Y ** 2, G

    Vs, Gs = V("store"); Vw, Gw = V("week"); Vsw, _ = V(["store", "week"])
    V2 = Vs + Vw - Vsw
    safeguard = V2 <= 0
    if safeguard:
        V2 = max(Vs, Vw)
    t = delta / np.sqrt(V2)
    dof = min(Gs, Gw) - 1
    ratio = np.sqrt(Vs) / se_boot if se_boot > 0 else np.nan
    return {"t_2way": t, "p_2way": 2 * stats.t.sf(abs(t), dof), "df_2way": dof, "safeguard_used": bool(safeguard),
            "se_store_linear": np.sqrt(Vs), "reliability_ratio": ratio, "reliable": bool(0.8 <= ratio <= 1.25)}


def dm_h1(a1, b1):
    """a1, b1: B1 rows (h = 1, origins 125-155). d_t = chain sum |eA| - |eB| per target week."""
    da = a1.assign(e=(a1.yhat - a1.y).abs()).groupby("target_week").e.sum()
    db = b1.assign(e=(b1.yhat - b1.y).abs()).groupby("target_week").e.sum()
    d = (da - db).to_numpy()
    n = len(d)
    g0 = d.var(ddof=0)
    dm = d.mean() / np.sqrt(g0 / n)
    hln = dm * np.sqrt((n + 1 - 2 * 1 + 0) / n)
    p = 2 * stats.t.sf(abs(hln), n - 1)
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(d, lags=[4], return_df=True)
    L = 3
    dc = d - d.mean()
    s = g0 + 2 * sum((1 - k / (L + 1)) * (dc[k:] * dc[:-k]).mean() for k in range(1, L + 1))
    nw = d.mean() / np.sqrt(max(s, 1e-12) / n)
    return {"dm_hln_stat": hln, "dm_p": p, "dm_mean_diff": d.mean(), "ljung_box_p_lag4": float(lb.lb_pvalue.iloc[0]),
            "dm_newey_west_stat": nw, "dm_nw_p": 2 * stats.t.sf(abs(nw), n - 1), "n_weeks": n}


def win_rate(a, b):
    wa = a.assign(e=(a.yhat - a.y).abs()).groupby("origin").agg(e=("e", "sum"), y=("y", "sum"))
    wb = b.assign(e=(b.yhat - b.y).abs()).groupby("origin").agg(e=("e", "sum"))
    return float(((wa.e / wa.y) < (wb.e / wa.y)).mean())


def compare(A, sa, B, sb, variant="E1", level="store_category", variant_b=None):
    a, b = _rows(A, sa, variant, level), _rows(B, sb, variant_b or variant, level)
    assert (a[["sid", "origin", "h"]].to_numpy() == b[["sid", "origin", "h"]].to_numpy()).all(), "rows differ"
    aB, bB = a[a.origin.between(125, 144)], b[b.origin.between(125, 144)]
    r = {"A": A, "seed_A": sa, "B": B, "seed_B": sb, "WAPE_A": (aB.yhat - aB.y).abs().sum() / aB.y.sum(),
         "WAPE_B": (bB.yhat - bB.y).abs().sum() / aB.y.sum()}
    r.update(store_bootstrap(aB, bB))
    r.update(twoway(aB, bB, r["se_boot"]))
    r.update(iid_series_bootstrap(aB, bB))
    r.update(dm_h1(a[a.h == 1], b[b.h == 1]))
    r["win_rate_origins"] = win_rate(aB, bB)
    return r


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def grade(rows: pd.DataFrame) -> pd.DataFrame:
    """rows: one comparison per row for ONE seed of the proposed model (A = proposed). Adds Holm p and the grade
    for that seed: A needs bootstrap (Holm) < 0.05 with CI excluding 0, reliable two-way (Holm) < 0.05 same sign,
    and no opposite-sign significant DM; B = bootstrap passes only; C = bootstrap fails. The grade refers to the
    direction of the point estimate (column `favoured`): delta < 0 favours the proposed model A."""
    rows = rows.copy()
    rows["p_boot_holm"] = holm(rows.p_boot)
    rows["p_2way_holm"] = holm(rows.p_2way)
    g = []
    for _, r in rows.iterrows():
        boot = r.p_boot_holm < 0.05 and (r.ci_hi < 0 or r.ci_lo > 0)
        tw = r.reliable and r.p_2way_holm < 0.05 and np.sign(r.t_2way) == np.sign(r.delta)
        dm_opp = r.dm_p < 0.05 and np.sign(r.dm_mean_diff) != np.sign(r.delta)
        g.append("C" if not boot else ("A" if tw and not dm_opp else "B"))
    rows["grade_this_seed"] = g
    rows["favoured"] = np.where(rows.delta < 0, rows.A, rows.B)       # the grade applies to this model's advantage
    return rows
