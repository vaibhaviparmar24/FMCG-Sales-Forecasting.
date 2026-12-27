"""Phase 23 (D35) - targeted store x category weekly experiments, validation only, no retraining.
Reuses the Phase 22 out-of-fold forecasts (read-only). Fitted parameters come from earlier folds only:
fold 3 <- folds 1-2, fold 2 <- fold 1. Run: python -m src.p23.experiments -> outputs/p23/*"""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd

from src.models import common as cm
from src.p22 import common as c22
from src.p22.model_experiments import load as load22

P = cm.ROOT / "outputs" / "p23"
P.mkdir(parents=True, exist_ok=True)
FOLDS = c22.FOLDS
SEEDS = cm.SEEDS
WGRID = np.round(np.arange(0, 1.0001, 0.05), 2)
G_C4A = np.round(np.arange(0.85, 1.1501, 0.01), 2)            # Phase 22 C4a grid (unchanged)
G_A = np.round(np.arange(0.80, 1.1001, 0.01), 2)              # D35 grid for A1-A3
G_B2 = np.round(np.arange(0.80, 1.1001, 0.05), 2)
SENS = {"S_0.89_0.97_1.00": (0.89, 0.97, 1.00), "S_0.87_0.95_1.00": (0.87, 0.95, 1.00), "S_0.91_0.99_1.00": (0.91, 0.99, 1.00),
        "S_0.85_0.95_1.00": (0.85, 0.95, 1.00), "S_0.93_0.98_1.00": (0.93, 0.98, 1.00)}
ENS21_W = {42: 0.35, 123: 0.40, 2025: 0.35}                     # Phase 21 frozen PatchTST weights (fitted on fold 3)


def _log_run(name, info):
    with open(P / "runs_p23.jsonl", "a") as f:
        f.write(json.dumps({"run": name, **info}, default=float) + "\n")


cm.log_run = _log_run


def log(step, info):
    with open(P / "experiment_log.jsonl", "a") as f:
        f.write(json.dumps({"step": step, "time": dt.datetime.now().isoformat(timespec="seconds"), **info}, default=float) + "\n")
    print(step, json.dumps(info, default=float)[:800], flush=True)


def wape(yh, y):
    return float(np.abs(np.asarray(yh) - np.asarray(y)).sum() / np.asarray(y).sum())


def load(seed):
    J = load22(seed)                                          # fold, sid, origin, h, m4, lgb, y, store/category, groups
    assert (J.origin + J.h).max() <= 125
    for k in (1, 2, 3):
        prof = c22.series_profile(FOLDS[k][0]).set_index("sid")
        s = J.fold == k
        sid = J.loc[s, "sid"]
        J.loc[s, "vq"] = sid.map(pd.qcut(prof.mean_units, 5, labels=[f"q{i}" for i in range(1, 6)]).astype(str)).to_numpy()
        J.loc[s, "vbin"] = sid.map(pd.cut(prof.mean_units, [-1, 3, 5, 8, 1e9], labels=["<3", "3-5", "5-8", ">=8"], right=False).astype(str)).to_numpy()
        J.loc[s, "terc_zero"] = (J.loc[s, "volume_tercile"] + "|" +
                                 sid.map(pd.Series(np.where(prof.zero_share > 0.05, "zero>5%", "zero<=5%"), index=prof.index)).astype(str)).to_numpy()
    return J


def fit_w(d, base_col_a="m4", base_col_b="lgb"):
    return float(min(WGRID, key=lambda w: wape(w * d[base_col_a] + (1 - w) * d[base_col_b], d.y)))


def fit_scale(d, base, col, grid):
    return {g: float(min(grid, key=lambda f: wape(f * base[x.index], x.y))) for g, x in d.groupby(col)}


def apply_scale(ev, base, col, f):
    return ev[col].map(f).fillna(1.0).astype(float).to_numpy() * np.asarray(base)


def candidates(J, ef):
    fit, ev = J[J.fold < ef], J[J.fold == ef]
    w = fit_w(fit)
    bfit, bev = w * fit.m4 + (1 - w) * fit.lgb, w * ev.m4 + (1 - w) * ev.lgb
    out, prm = {}, {"w_global": w}
    out["REF_LightGBM_median_alone"] = ev.lgb.to_numpy()
    out["REF_ENS21_recipe"] = bev.to_numpy()
    f4 = fit_scale(fit, bfit, "volume_tercile", G_C4A); prm["C4a"] = f4
    c4a = apply_scale(ev, bev, "volume_tercile", f4)
    out["REF_C4a"] = c4a
    for name, col in (("A1_volume_quintile_scaling", "vq"), ("A2_absolute_volume_bin_scaling", "vbin"), ("A3_tercile_x_zero_scaling", "terc_zero")):
        f = fit_scale(fit, bfit, col, G_A); prm[name] = f
        out[name] = apply_scale(ev, bev, col, f)
    fb1 = {g: 1 - 0.5 * (1 - v) for g, v in f4.items()}; prm["B1_shrunk_half"] = fb1
    out["B1_C4a_factors_shrunk_half"] = apply_scale(ev, bev, "volume_tercile", fb1)
    fb2 = fit_scale(fit, bfit, "volume_tercile", G_B2); prm["B2_coarse_grid"] = fb2
    out["B2_C4a_coarse_grid_0.05"] = apply_scale(ev, bev, "volume_tercile", fb2)
    fl = fit_scale(fit, fit.lgb, "volume_tercile", G_C4A); prm["D1"] = fl
    out["D1_LightGBM_alone_with_tercile_scaling"] = apply_scale(ev, ev.lgb, "volume_tercile", fl)
    wt = {g: fit_w(x) for g, x in fit.groupby("volume_tercile")}; prm["D3_w_by_tercile"] = wt
    wfit = fit.volume_tercile.map(wt).to_numpy(); wev = ev.volume_tercile.map(wt).fillna(w).to_numpy()
    b3f = pd.Series(wfit * fit.m4 + (1 - wfit) * fit.lgb, index=fit.index)
    f3 = fit_scale(fit, b3f, "volume_tercile", G_C4A); prm["D3_scales"] = f3
    out["D3_tercile_weights_with_tercile_scaling"] = apply_scale(ev, wev * ev.m4 + (1 - wev) * ev.lgb, "volume_tercile", f3)
    return ev, out, prm


def metrics(ev, yh):
    e = ev.assign(yhat=np.asarray(yh))
    m = c22.metrics(e)
    lo = e[e.volume_tercile == "low"]
    m["Bias_low_tercile"] = float((lo.yhat - lo.y).sum() / lo.y.sum())
    return m


def boot_ci(ev, a, b, R=2000, seed=0):
    d = pd.DataFrame({"s": ev.store_id.to_numpy(), "ea": np.abs(np.asarray(a) - ev.y.to_numpy()), "eb": np.abs(np.asarray(b) - ev.y.to_numpy()), "y": ev.y.to_numpy()})
    g = d.groupby("s")[["ea", "eb", "y"]].sum().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), (R, len(g)))
    s = g[idx].sum(1)
    q = np.quantile((s[:, 0] - s[:, 1]) / s[:, 2], [0.025, 0.975])
    return float(q[0]), float(q[1])


def low_volume_diagnosis(J):
    rows = []
    for k in (1, 2, 3):
        prof = c22.series_profile(FOLDS[k][0])
        d = J[J.fold == k]
        for g, x in d.groupby("volume_tercile"):
            p = prof[prof.volume_tercile == g]
            rows.append({"fold": k, "volume_tercile": g, "series": len(p), "mean_units": p.mean_units.mean(), "zero_share": p.zero_share.mean(),
                         "share_of_units": x.y.sum() / d.y.sum(), "WAPE_LightGBM": wape(x.lgb, x.y), "Bias_LightGBM": float((x.lgb - x.y).sum() / x.y.sum()),
                         "median_ratio_actual_to_forecast": float(np.median(x.y / np.maximum(x.lgb, 1e-6))),
                         "share_actual_below_forecast": float((x.y < x.lgb).mean())})
    return pd.DataFrame(rows)


def residual_persistence(J):
    res = {}
    r = {}
    for ef in (2, 3):
        ev, out, _ = candidates(J, ef)
        r[ef] = ev.assign(e=out["REF_C4a"] - ev.y.to_numpy())
    r[2]["ct"] = r[2].category_id + "|" + r[2].volume_tercile
    r[3]["ct"] = r[3].category_id + "|" + r[3].volume_tercile
    for lvl in ("sid", "store_id", "ct"):
        a, b = r[2].groupby(lvl).e.mean(), r[3].groupby(lvl).e.mean()
        j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
        res[lvl] = {"corr": float(j.corr().iloc[0, 1]), "sign_agreement": float((np.sign(j.a) == np.sign(j.b)).mean()), "units": len(j)}
    res["correction_supported"] = bool((res["sid"]["corr"] >= 0.3 and res["sid"]["sign_agreement"] >= 0.6) or res["store_id"]["corr"] >= 0.3)
    return res


def main():
    rows, prms, sens, diag, pers = [], {}, [], [], {}
    for s in SEEDS:
        J = load(s)
        if s == 42:
            diag = low_volume_diagnosis(J)
        pers[s] = residual_persistence(J)
        for ef in (2, 3):
            ev, out, prm = candidates(J, ef)
            prms[f"seed{s}_fold{ef}"] = prm
            ref = out["REF_C4a"]
            for name, yh in out.items():
                m = metrics(ev, yh)
                r = {"seed": s, "fold": ef, "candidate": name, **m, "dWAPE_vs_C4a": m["WAPE"] - wape(ref, ev.y)}
                if ef == 3 and not name.startswith("REF_C4a"):
                    r["ci_lo"], r["ci_hi"] = boot_ci(ev, yh, ref)
                rows.append(r)
        for k in (1, 2, 3):                                    # non-fitted references on every fold
            d = J[J.fold == k]
            w = ENS21_W[s]
            for name, yh in (("REF_ENS21_frozen_weights (look-ahead/in-sample)", w * d.m4 + (1 - w) * d.lgb),
                             ("REF_LightGBM_median_alone", d.lgb)):
                if name.startswith("REF_LightGBM") and k > 1:
                    continue
                rows.append({"seed": s, "fold": k, "candidate": name, **metrics(d, yh)})
            base = d.lgb.to_numpy() if k == 1 else None
            if k > 1:
                ev, out, _ = candidates(J, k)
                base = out["REF_ENS21_recipe"]
                d = ev
            for nm, (lo, mi, hi) in SENS.items():               # sensitivity only (not selectable)
                f = {"low": lo, "mid": mi, "high": hi}
                yh = apply_scale(d, base, "volume_tercile", f)
                sens.append({"seed": s, "fold": k, "factor_set": nm, **metrics(d, yh)})
    R = pd.DataFrame(rows)
    R.to_csv(P / "validation_comparison_by_seed.csv", index=False)
    diag.to_csv(P / "low_volume_diagnosis.csv", index=False)
    pd.DataFrame(sens).to_csv(P / "sensitivity_fixed_factor_sets.csv", index=False)
    json.dump(prms, open(P / "fitted_parameters.json", "w"), indent=1, default=float)
    log("residual_persistence", {"by_seed": pers, "correction_tested": any(v["correction_supported"] for v in pers.values())})
    # summary: fold-wise and overall (pooled folds 2+3) per candidate, mean over seeds
    cols = ["WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias", "Bias_low_tercile"]
    F = R.groupby(["candidate", "fold"])[cols].mean().reset_index()
    F.to_csv(P / "validation_comparison_foldwise.csv", index=False)
    # pooled overall (folds 2+3) recomputed from row-level forecasts
    pooled = []
    for s in SEEDS:
        J = load(s)
        evs, outs = [], {}
        for ef in (2, 3):
            ev, out, _ = candidates(J, ef)
            evs.append(ev)
            for k, v in out.items():
                outs.setdefault(k, []).append(v)
        E = pd.concat(evs)
        for k, v in outs.items():
            pooled.append({"seed": s, "candidate": k, **metrics(E, np.concatenate(v))})
    PO = pd.DataFrame(pooled).groupby("candidate")[cols].mean().reset_index()
    PO.to_csv(P / "validation_comparison_overall_folds2_3.csv", index=False)
    # selection rule
    sel = []
    c4 = R[(R.candidate == "REF_C4a")]
    for c in [x for x in R.candidate.unique() if x[0] in "ABD" or x.startswith("C")]:
        f3, f2 = R[(R.candidate == c) & (R.fold == 3)], R[(R.candidate == c) & (R.fold == 2)]
        b3 = c4[c4.fold == 3].set_index("seed")
        g = {"candidate": c, "fold3_dWAPE": f3.dWAPE_vs_C4a.mean(), "fold2_dWAPE": f2.dWAPE_vs_C4a.mean(),
             "r1_size": f3.dWAPE_vs_C4a.mean() <= -0.001, "r2_fold2": f2.dWAPE_vs_C4a.mean() < 0,
             "r3_all_seeds": bool((f3.dWAPE_vs_C4a < 0).all()), "r4_ci": bool((f3.ci_hi < 0).all()),
             "r5_bias_guard": bool((f3.Bias >= -0.05).all() and (f3.Bias_low_tercile >= -0.10).all()
                                   and (f3.set_index("seed").Bias >= b3.Bias - 0.010).all()),
             "r6_rmse_guard": bool((f3.set_index("seed").RMSE <= b3.RMSE * 1.005).all()),
             "fold3_WAPE": f3.WAPE.mean(), "fold3_Bias": f3.Bias.mean(), "fold3_RMSE": f3.RMSE.mean()}
        g["qualifies"] = bool(g["r1_size"] and g["r2_fold2"] and g["r3_all_seeds"] and g["r4_ci"] and g["r5_bias_guard"] and g["r6_rmse_guard"])
        sel.append(g)
    S = pd.DataFrame(sel).sort_values("fold3_dWAPE")
    S.to_csv(P / "selection_rule_check.csv", index=False)
    q = S[S.qualifies]
    chosen = q.iloc[0].candidate if len(q) else None
    selection = {"frozen_at": dt.datetime.now().isoformat(timespec="seconds"), "objective": "store x category weekly WAPE (1,400 series)",
                 "final_test_weeks_read": False, "test_metrics_computed": False,
                 "qualifying_candidates": q.candidate.tolist(), "selected": chosen or "C4a (Phase 22) retained",
                 "decision": (f"{chosen} met all six D35 rules" if chosen else "no Phase 23 candidate met the D35 rules; Phase 22 C4a retained"),
                 "C4a_reference_fold3_WAPE_mean": float(c4[c4.fold == 3].WAPE.mean()),
                 "C4a_frozen_configuration": "outputs/p22/selection_p22.json; unscored test-period forecasts in outputs/forecasts/store_category/P22_frozen_unscored/",
                 "residual_correction_tested": any(v["correction_supported"] for v in pers.values()),
                 "frozen_before_any_future_evaluation": True}
    json.dump(selection, open(P / "selection_p23.json", "w"), indent=1, default=float)
    log("selection", {"sha256": hashlib.sha256(open(P / "selection_p23.json", "rb").read()).hexdigest(), **selection})
    pd.set_option("display.width", 250)
    print(F.pivot(index="candidate", columns="fold", values="WAPE").round(5).to_string())
    print(PO.round(5).to_string()); print(S.round(5).to_string()); print(diag.round(3).to_string())


if __name__ == "__main__":
    print(cm.verify_approved()); main(); print(cm.verify_approved())
