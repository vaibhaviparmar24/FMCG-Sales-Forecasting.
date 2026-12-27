"""Decomposition deep models under LSSG (5.0): M5 STL-DCSInformer-ETS (base paper, 5.1) and the ablation
STL-TFT-ETS (A1 / A2: same STL(52) + ETS(A,A,M) frame as M5, TFT backbone on g = y - S as in 5.2).

M5 (5.1): RF-RFE-selected features; one DCSInformer for the trend and one for the remainder; labels
  T_lab(t0+h) = trend at t0+h of D(min(t0+12, F)),  R_lab = y - T_lab - S_hat(t0+h|t0);  y_hat = T_hat + R_hat + S_hat.
  Fluctuation module (paper eq. 8-10, weekly): time value woy/52 - 0.5, +0.1 (weight) for weeks within +-1
  (time_window) of a key fluctuation week; key weeks = weeks-of-year whose mean |log return| of chain units over the
  fit window exceeds mean + 1 sd (D23).
Training origins: complete-period rule t0 >= s_i + 103 (period 52); fold 3 (F = 113) is the only tuning fold.
Run: python -m src.models.decomp_deep --model M5 --seed 42      |   --model STL_TFT_ETS --seed 42
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.models import common as cm, deep, lssg, runner, tasks
from src.models.deep import W, Samples

QS = [0.1, 0.5, 0.9]


def build_stl52_cache(level="store_category"):
    """LSSG cache: causal STL(52) for origins 103-155 and ETS(A,A,M) S_hat (13-week refit grid, state filtering)."""
    D = cm.load_level(level)
    C = lssg.decompose(D, (52,), np.arange(103, 156))
    E = lssg.seasonal_forecasts(C, D, "AAM", 13)
    np.savez_compressed(cm.ROOT / f"data/decomposition_cache/{level}_P52_start1_ETS_AAM_bE13.npz", Shat=E["Shat"],
                        origins=C["origins"], sids=C["sids"])
    cm.log_run(f"LSSG_STL52/{level}", {"decomp_s": C["seconds"], "ets_s": E["seconds"], "ets_fail": E["n_fail"],
                                       "nan_shat": int(np.isnan(E["Shat"]).sum())})


def load_stl52(D):
    p = cm.ROOT / f"data/decomposition_cache/{D['level']}_P52_start1_ETS_AAM_bE13.npz"
    if not p.exists():
        build_stl52_cache(D["level"])
    C = lssg.load_cache(D, (52,))
    E = np.load(p)
    return C, E["Shat"]


def fluctuation_time_feature(D, F):
    tot = np.nansum(D["YF"][:, :F], 0)
    r = np.abs(np.diff(np.log(np.maximum(tot, 1.0))))
    woy = D["woy"][1:F]
    s = pd.Series(r).groupby(woy).mean()
    key = s.index[s > s.mean() + s.std()].to_numpy()
    near = np.isin(D["woy"], key) | np.isin(D["woy"], (key % 52) + 1) | np.isin(D["woy"], ((key - 2) % 52) + 1)
    return (D["woy"] / 52.0 - 0.5 + 0.1 * near).astype(np.float32), sorted(map(int, key))


def rf_rfe(D, seed=42):
    """RF-RFE (paper 3.x) on training folds only: RFECV(RandomForest) with the three validation folds as
    time-ordered splits; target y(t0+1); candidate features = the 33 L features at the origin."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.feature_selection import RFECV
    rows = []
    for t0 in range(13, 124):
        y = D["Y"][:, t0]
        ok = ~np.isnan(y)
        rows.append((np.full(ok.sum(), t0), D["L"][ok, t0 - 1], y[ok]))
    t = np.concatenate([r[0] for r in rows]); X = np.concatenate([r[1] for r in rows]); y = np.concatenate([r[2] for r in rows])
    X = np.nan_to_num(X, nan=-1.0)
    rng = np.random.default_rng(seed)
    keep = rng.choice(len(y), min(60000, len(y)), replace=False)
    t, X, y = t[keep], X[keep], y[keep]
    splits = [(np.where(t + 1 <= Fk)[0], np.where((t >= Fk) & (t + 1 <= Fk + 12))[0]) for Fk, _ in cm.FOLDS]
    sel = RFECV(RandomForestRegressor(100, max_depth=10, min_samples_leaf=20, n_jobs=2, random_state=seed),
                step=3, cv=splits, scoring="neg_mean_absolute_error", min_features_to_select=3).fit(X, y)
    feats = [c for c, s in zip(D["lcols"], sel.support_) if s]
    rank = pd.DataFrame({"feature": D["lcols"], "rank": sel.ranking_, "selected": sel.support_}).sort_values("rank")
    rank.to_csv(cm.out("models", f"M5_rf_rfe_ranking_{D['level']}.csv"), index=False)
    json.dump({"selected": feats, "cv_mae_by_n_features": (-sel.cv_results_["mean_test_score"]).tolist()},
              open(cm.out("models", f"M5_rf_rfe_selected_{D['level']}.json"), "w"), indent=1)
    return feats


def samples(D, C, Shat, origins_by_sid, F, comp, lcols, tf, label_F):
    """comp in {'T','R','G'}; G = y - S (TFT target with base S_hat)."""
    opos = {int(o): j for j, o in enumerate(C["origins"])}
    sids, t0s = [], []
    for i, ts in origins_by_sid.items():
        for t in ts:
            sids.append(i); t0s.append(t)
    sids, t0s = np.array(sids), np.array(t0s)
    j = np.array([opos[t] for t in t0s])
    wk = t0s[:, None] - W + np.arange(W)
    if comp == "T":
        past = C["T"][sids[:, None], j[:, None], wk]
    elif comp == "R":
        past = C["R"][sids[:, None], j[:, None], wk]
    else:
        past = D["YF"][sids[:, None], wk] - C["S"][sids[:, None], j[:, None], 0, wk]
    sh = Shat[sids, j]                                        # [n, H]
    tw = t0s[:, None] + np.arange(1, cm.H + 1)
    y = tasks.labels(D, sids, t0s, label_F)
    if comp == "G":
        lab, base = y, sh                                     # loss on y = S_hat + g_hat (g_lab = y - S_hat)
    else:
        u = np.minimum(np.minimum(t0s + 12, label_F), int(C["origins"].max()))   # test samples: labels unused
        Tlab = C["T"][sids[:, None], np.array([opos[x] for x in u])[:, None], np.minimum(tw, cm.N_WEEKS) - 1]
        Tlab = np.where(tw <= label_F, Tlab, np.nan)
        lab = Tlab if comp == "T" else y - Tlab - sh
        base = None
    return Samples(D, sids, t0s, past, lab, base=base, lcols=lcols, time_feat=tf)


def origin_sets(D, lo_hi):
    out_ = {}
    for i in range(len(D["Y"])):
        a = lssg.first_origin(int(D["s"][i]), (52,))
        r = [t for t in range(max(a, lo_hi[0]), lo_hi[1] + 1)]
        if r:
            out_[i] = r
    return out_


def run(model="M5", seed=42, level="store_category"):
    print(cm.verify_approved())
    D = cm.load_level(level)
    var = "E1" if level == "store_category" else "S3"
    C, Shat = load_stl52(D)
    trA_o, va_o, trB_o = origin_sets(D, (0, 112)), origin_sets(D, (113, 124)), origin_sets(D, (0, 124))
    te_o = {i: list(range(125, 156)) for i in range(len(D["Y"]))}
    info = {}
    if model == "M5":
        fp = cm.out("models", f"M5_rf_rfe_selected_{level}.json")
        lcols = json.load(open(fp))["selected"] if fp.exists() else rf_rfe(D)
        tfA, keyA = fluctuation_time_feature(D, 113)
        tfB, keyB = fluctuation_time_feature(D, 125)
        info.update({"rf_rfe_features": lcols, "key_fluctuation_woy_fold3": keyA, "key_fluctuation_woy_final": keyB})
        preds, vals = {}, {}
        for comp in ("T", "R"):
            mk = lambda c=comp: deep.DCSInformer(len(lcols))
            SA = tasks.drop_unlabeled(samples(D, C, Shat, trA_o, 113, comp, lcols, tfA, 113))
            SV = tasks.drop_unlabeled(samples(D, C, Shat, va_o, 125, comp, lcols, tfA, 125))
            SB = tasks.drop_unlabeled(samples(D, C, Shat, trB_o, 125, comp, lcols, tfB, 125))
            ST = samples(D, C, Shat, te_o, 156, comp, lcols, tfB, 156)
            SVf = samples(D, C, Shat, va_o, 125, comp, lcols, tfA, 125)
            mA, mB, inf = runner.two_stage(f"M5_{comp}_{level}", mk, SA, SV, SB, seed)
            info[comp] = inf
            preds[comp] = deep.forecast(mB, ST)
            vals[comp] = deep.forecast(mA, SVf)
        out = []
        for P, origins in ((preds, te_o), (vals, va_o)):
            df = P["T"][["sid", "origin", "h"]].copy()
            opos = {int(o): j for j, o in enumerate(C["origins"])}
            sh = Shat[df.sid.to_numpy(), np.array([opos[o] for o in df.origin]), df.h.to_numpy() - 1]
            df["T_hat"], df["R_hat"], df["S_hat"] = P["T"].yhat_raw.to_numpy(), P["R"].yhat_raw.to_numpy(), sh
            df["yhat_raw"] = df.T_hat + df.R_hat + df.S_hat
            df["yhat"] = df.yhat_raw.clip(lower=0)
            out.append(df)
        F_, V_ = out
        info["clipped_share"] = float((F_.yhat_raw < 0).mean())
        assert cm.check_complete(F_, len(D["Y"]))
        cm.save_forecasts(F_, "M5", seed, var, level)
        cm.save_forecasts(V_, "M5", seed, "validation_fold3", level)
    else:                                                    # STL-TFT-ETS (A1/A2)
        mk = lambda: deep.TFT(2 + len(D["lcols"]), len(D["kcols"]) + 2, D["static_card"])
        SA = tasks.drop_unlabeled(samples(D, C, Shat, trA_o, 113, "G", None, None, 113))
        SV = tasks.drop_unlabeled(samples(D, C, Shat, va_o, 125, "G", None, None, 125))
        SB = tasks.drop_unlabeled(samples(D, C, Shat, trB_o, 125, "G", None, None, 125))
        ST = samples(D, C, Shat, te_o, 156, "G", None, None, 156)
        mA, mB, inf = runner.two_stage("STL_TFT_ETS", mk, SA, SV, SB, seed, QS)
        info.update(inf)
        F_ = deep.forecast(mB, ST, QS)
        for c in ("yhat", "q10", "q90"):
            F_[c] = F_[f"{'q50' if c == 'yhat' else c}_raw"].clip(lower=0)
        info["clipped_share"] = float((F_.yhat_raw < 0).mean())
        assert cm.check_complete(F_, len(D["Y"]))
        cm.save_forecasts(F_, "STL_TFT_ETS", seed, "ablations")
    cm.log_run(f"{model}/seed{seed}/summary", info)
    print(model, seed, json.dumps(info, default=str)[:1500])
    print(cm.verify_approved())


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--model", default="M5"); a.add_argument("--seed", type=int, default=42)
    a.add_argument("--level", default="store_category")
    x = a.parse_args()
    run(x.model, x.seed, x.level)
