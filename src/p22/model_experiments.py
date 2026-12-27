"""Phase 22 Step 4-6 - model experiments vs the ENS21 recipe (validation only, D34).
Post-model parameters are fitted on earlier folds only: primary = fold 3 (fitted on folds 1-2), secondary = fold 2 (fitted
on fold 1). Run: python -m src.p22.model_experiments -> outputs/p22/models/*"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.models import common as cm
from src.p22.common import FC, FOLDS, P, SEEDS, attach, fold_frame, log, metrics, series_profile
from src.p22.lgb_folds import base_X, fit_fold

O = P / "models"
O.mkdir(exist_ok=True)
GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
SCALES = np.round(np.arange(0.85, 1.1501, 0.01), 2)
KEY = ["sid", "origin", "h"]


def wape(yh, y):
    return float(np.abs(yh - y).sum() / y.sum())


def best_w(d):
    return min(GRID, key=lambda w: wape(w * d.m4 + (1 - w) * d.lgb, d.y))


def segmented_lgb():
    """LightGBM-median trained separately per volume tercile (terciles from data <= fold training end)."""
    p = FC / "P22_validation" / "LGB_segmented_volume__seed42.parquet"
    if p.exists():
        return pd.read_parquet(p)
    X, cols, cats = base_X()
    parts, info = [], {}
    for k in (1, 2, 3):
        T = FOLDS[k][0]
        terc = series_profile(T).set_index("sid").volume_tercile
        seg = X.sid.map(terc).to_numpy()
        for g in ("low", "mid", "high"):
            V, it, _ = fit_fold(X, cols, cats, k, rows=(seg == g))
            parts.append(fold_frame(V, k)); info[f"fold{k}_{g}_rounds"] = it
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(p, index=False)
    log("segmented_lgb", info)
    return out


def load(seed):
    m4 = pd.read_parquet(FC / "P22_validation" / f"M4_oof__seed{seed}.parquet").rename(columns={"yhat": "m4"})
    lgb = pd.read_parquet(FC / "P22_validation" / "LGB_base_54__seed42.parquet").rename(columns={"yhat": "lgb"})
    seg = segmented_lgb().rename(columns={"yhat": "lgb_seg"})
    J = m4.merge(lgb[KEY + ["lgb"]], on=KEY).merge(seg[KEY + ["lgb_seg"]], on=KEY)
    J = attach(J)
    for k in (1, 2, 3):                                     # demand groups from data <= fold training end (no look-ahead)
        prof = series_profile(FOLDS[k][0]).set_index("sid")
        sel = J.fold == k
        J.loc[sel, "volume_tercile"] = J.loc[sel, "sid"].map(prof.volume_tercile).to_numpy()
        J.loc[sel, "zero_band"] = J.loc[sel, "sid"].map(pd.cut(prof.zero_share, [-0.001, 0.05, 0.15, 1], labels=["<=5%", "5-15%", ">15%"]).astype(str)).to_numpy()
    J["hgroup"] = pd.cut(J.h, [0, 4, 8, 12], labels=["h1-4", "h5-8", "h9-12"]).astype(str)
    return J


def seg_weights(fit, col, alpha, wg):
    out = {}
    for g, d in fit.groupby(col):
        out[g] = alpha * best_w(d) + (1 - alpha) * wg
    return out


def candidates(J, eval_fold):
    fit = J[J.fold < eval_fold]
    ev = J[J.fold == eval_fold].copy()
    wg = best_w(fit)
    res, params = {}, {}
    res["C0_ENS21_recipe_global_weight"] = wg * ev.m4 + (1 - wg) * ev.lgb
    params["C0"] = {"w_m4": wg}
    # alpha (shrinkage of segment weights) chosen on fold 2 with weights fitted on fold 1
    f1, f2 = J[J.fold == 1], J[J.fold == 2]
    for col, name in (("category_id", "C1_category_weights"), ("store_id", "C2_store_weights")):
        wg1 = best_w(f1)
        sc = {}
        for a in (0, 0.25, 0.5, 0.75, 1.0):
            ws = seg_weights(f1, col, a, wg1)
            w = f2[col].map(ws).fillna(wg1)
            sc[a] = wape(w * f2.m4 + (1 - w) * f2.lgb, f2.y)
        a = min(sc, key=sc.get)
        ws = seg_weights(fit, col, a, wg)
        w = ev[col].map(ws).fillna(wg)
        res[name] = w * ev.m4 + (1 - w) * ev.lgb
        params[name] = {"alpha": a, "alpha_scores_fold2": sc}
    wsg = best_w(fit.assign(lgb=fit.lgb_seg))
    res["C3_segmented_lgb_ensemble"] = wsg * ev.m4 + (1 - wsg) * ev.lgb_seg
    params["C3"] = {"w_m4": wsg}
    base_fit = wg * fit.m4 + (1 - wg) * fit.lgb
    for col, name in (("volume_tercile", "C4a_volume_group_scaling"), ("zero_band", "C4b_zero_share_group_scaling")):
        sc = {g: min(SCALES, key=lambda s: wape(s * base_fit[d.index], d.y)) for g, d in fit.groupby(col)}
        res[name] = ev[col].map(sc).astype(float) * res["C0_ENS21_recipe_global_weight"]
        params[name] = sc
    return ev, res, params


def store_boot(ev, a, b, R=2000, seed=0):
    d = pd.DataFrame({"s": ev.store_id.to_numpy(), "ea": np.abs(a - ev.y).to_numpy(), "eb": np.abs(b - ev.y).to_numpy(), "y": ev.y.to_numpy()})
    g = d.groupby("s")[["ea", "eb", "y"]].sum().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (R, len(g)))
    s = g[idx].sum(1)
    dl = (s[:, 0] - s[:, 1]) / s[:, 2]
    return float(np.quantile(dl, 0.025)), float(np.quantile(dl, 0.975))


def main():
    rows, sub, par, persist = [], [], {}, {}
    for s in SEEDS:
        J = load(s)
        # C5 precondition (D34): residual correction is tested only if residual patterns persist across folds (corr >= 0.3)
        r2 = J[J.fold == 2]; w1 = best_w(J[J.fold == 1]); r2 = r2.assign(e=w1 * r2.m4 + (1 - w1) * r2.lgb - r2.y)
        r3 = J[J.fold == 3]; w12 = best_w(J[J.fold < 3]); r3 = r3.assign(e=w12 * r3.m4 + (1 - w12) * r3.lgb - r3.y)
        persist[s] = {lvl: float(pd.concat([r2.groupby(lvl).e.mean(), r3.groupby(lvl).e.mean()], axis=1).corr().iloc[0, 1])
                      for lvl in ("store_id", "sid", "category_id")}
        for ef in (3, 2):
            ev, res, params = candidates(J, ef)
            par[f"seed{s}_fold{ef}"] = params
            base = res["C0_ENS21_recipe_global_weight"]
            for name, yh in res.items():
                e = ev.assign(yhat=yh.to_numpy())
                m = metrics(e)
                r = {"seed": s, "eval_fold": ef, "candidate": name, **m, "delta_WAPE_vs_C0": m["WAPE"] - wape(base, ev.y)}
                if ef == 3 and name != "C0_ENS21_recipe_global_weight":
                    r["ci_lo"], r["ci_hi"] = store_boot(ev, yh, base)
                    cb = e.assign(b=base.to_numpy())
                    cat = cb.groupby("category_id").apply(lambda d: wape(d.yhat, d.y) < wape(d.b, d.y), include_groups=False)
                    r["categories_improved"] = int(cat.sum())
                    top = e.assign(ae=(base - e.y).abs()).groupby("store_id").ae.sum().nlargest(10).index
                    x = cb[~cb.store_id.isin(top)]
                    r["delta_excl_top10_error_stores"] = wape(x.yhat, x.y) - wape(x.b, x.y)
                rows.append(r)
                if ef == 3:
                    for by in ("store_id", "category_id", "hgroup", "volume_tercile", "zero_band"):
                        for g, d in e.groupby(by):
                            sub.append({"seed": s, "candidate": name, "by": by, "group": g, **metrics(d)})
        # frozen Phase 21 ENS21 (weights fitted on fold 3 -> in-sample on fold 3; reported for information only)
        f21 = attach(fold_frame(pd.read_parquet(FC / "P21_validation" / f"ENS21__seed{s}.parquet"), 3))
        rows.append({"seed": s, "eval_fold": 3, "candidate": "ENS21_frozen_P21_weights (in-sample on fold 3; info only)", **metrics(f21)})
    R = pd.DataFrame(rows)
    R.to_csv(O / "candidates_by_seed.csv", index=False)
    pd.DataFrame(sub).to_csv(O / "candidates_subgroups_fold3.csv", index=False)
    json.dump(par, open(O / "fitted_parameters.json", "w"), indent=1, default=float)
    # selection rule (D34)
    sel = []
    for c, d in R[R.candidate.str.startswith("C") & ~R.candidate.str.startswith("C0")].groupby("candidate"):
        f3, f2 = d[d.eval_fold == 3], d[d.eval_fold == 2]
        rule = {"candidate": c, "fold3_mean_delta": f3.delta_WAPE_vs_C0.mean(), "fold2_mean_delta": f2.delta_WAPE_vs_C0.mean(),
                "i_size_le_-0.002": f3.delta_WAPE_vs_C0.mean() <= -0.002, "ii_all_seeds_improve": bool((f3.delta_WAPE_vs_C0 < 0).all()),
                "iii_fold2_improves": f2.delta_WAPE_vs_C0.mean() < 0, "iv_ci_excludes_0_all_seeds": bool((f3.ci_hi < 0).all()),
                "v_categories_ge6_and_excl_top10": bool((f3.categories_improved >= 6).all() and (f3.delta_excl_top10_error_stores < 0).all()),
                "fold3_mean_WAPE": f3.WAPE.mean()}
        rule["selected"] = bool(rule["i_size_le_-0.002"] and rule["ii_all_seeds_improve"] and rule["iii_fold2_improves"]
                                and rule["iv_ci_excludes_0_all_seeds"] and rule["v_categories_ge6_and_excl_top10"])
        sel.append(rule)
    S = pd.DataFrame(sel).sort_values("fold3_mean_delta")
    S.to_csv(O / "selection_rule_check.csv", index=False)
    g = R.groupby(["eval_fold", "candidate"])[["WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias"]].mean()
    g.reset_index().to_csv(O / "candidates_mean_over_seeds.csv", index=False)
    c5 = any(v >= 0.3 for d in persist.values() for k, v in d.items() if k != "category_id")
    log("residual_persistence_C5_precondition", {"corr_fold2_vs_fold3_mean_residual": persist, "C5_tested": c5,
        "note": "category-level correlation is reported but uses only 10 points"})
    log("model_experiments", {"mean_over_seeds": g.round(5).reset_index().to_dict("records"), "selection": S.round(5).to_dict("records")})
    pd.set_option("display.width", 250)
    print(g.round(5).to_string()); print(S.round(5).to_string())


if __name__ == "__main__":
    print(cm.verify_approved()); main(); print(cm.verify_approved())
