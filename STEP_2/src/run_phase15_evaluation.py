"""Phase 15 - evaluation, inference, ablations, S1-S3 (frozen methodology 8, 9, 10). Reads saved forecasts only.

Outputs (outputs/metrics, outputs/statistics, outputs/figures, outputs/explainability):
  e1_metrics.csv (every model / seed / view), e1_summary.csv (mean +- sd over seeds), e1_breakdowns.csv,
  inference_e1.csv (bootstrap, two-way, DM, win rate, Holm, grades), ablations.csv, s1_s2_s3.csv,
  truncation_bias.csv, timing.csv, figures/*.png, SHAP for M2 and the M7 corrector.
Run: python -m src.run_phase15_evaluation
"""
from __future__ import annotations

import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation import inference as inf, metrics as ev
from src.models import common as cm

FC = cm.ROOT / "outputs" / "forecasts"
MODELS = ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "figure.dpi": 110})


def available(variant="E1", level="store_category"):
    out = {}
    for f in sorted(glob.glob(str(FC / level / variant / "*.parquet"))):
        m, s = re.match(r"(.+)__seed(\w+)\.parquet", os.path.basename(f)).groups()
        out.setdefault(m, []).append(int(s))
    return {m: sorted(v, key=lambda x: (x != 42, x)) for m, v in out.items()}     # primary seed 42 first


def metric_table(variant="E1", level="store_category", models=None):
    av = available(variant, level)
    rows = [ev.all_metrics(m, s, variant, level) for m in (models or av) if m in av for s in av[m]]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarise(T: pd.DataFrame):
    num = ["WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias", "Coverage80", "Pinball_50"]
    num = [c for c in num if c in T]
    g = T.groupby(["model", "view"])[num]
    S = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).join(T.groupby(["model", "view"]).seed.nunique().rename("n_seeds"))
    return S.reset_index()


def proposed_model():
    runs = [json.loads(l) for l in open(cm.ROOT / "outputs/logs/runs.jsonl")]
    ret = {r["run"].split("seed")[-1]: r["retained"] for r in runs if r["run"].startswith("M7/store_category/E1/")}
    return ("M7" if ret and all(ret.values()) else "M6"), ret


def inference_e1():
    av = available()
    prop, ret = proposed_model()
    out = []
    for s in av.get(prop, []):
        rows = []
        for B in MODELS:
            if B == prop or B not in av:
                continue
            sb = s if s in av[B] else av[B][0]
            rows.append(inf.compare(prop, s, B, sb))
        out.append(inf.grade(pd.DataFrame(rows)))
    R = pd.concat(out, ignore_index=True)
    def final(g):
        if g.favoured.nunique() > 1 or (g.grade_this_seed == "C").any():
            return "C"                                          # not significant, or direction differs between seeds
        return "A" if (g.grade_this_seed == "A").all() else "B"
    fin = R.groupby("B")[["grade_this_seed", "favoured"]].apply(final)
    R["grade_final_all_seeds"] = R.B.map(fin)
    R["favoured_all_seeds"] = R.B.map(R.groupby("B").favoured.agg(lambda f: f.iloc[0] if f.nunique() == 1 else "mixed"))
    R["proposed"] = prop
    R["m7_retention_by_seed"] = json.dumps(ret)
    return R


def breakdowns(models=MODELS):
    av = available()
    D = cm.load_level()
    Y = D["Y"][:, :125]
    nz = (Y > 0).sum(1); obs = (~np.isnan(Y)).sum(1)
    adi = obs / np.maximum(nz, 1)
    cv2 = np.array([np.var(r[r > 0]) / np.mean(r[r > 0]) ** 2 if (r > 0).sum() > 1 else np.nan for r in Y])
    dc = np.select([(adi <= 1.32) & (cv2 <= .49), (adi <= 1.32) & (cv2 > .49), (adi > 1.32) & (cv2 <= .49)],
                   ["smooth", "erratic", "intermittent"], "lumpy")
    rows = []
    for m in models:
        for s in av.get(m, []):
            S = ev.scored(m, s)
            B = S[S["mask"] & S.origin.between(125, 144)].copy()
            B["demand_class"] = dc[B.sid]
            B["ae"] = (B.yhat - B.y).abs()
            for dim in ("bucket", "category_id", "store_type", "store_state", "demand_class"):
                g = B.groupby(dim, observed=True).agg(ae=("ae", "sum"), y=("y", "sum"), n=("y", "size"))
                for k, r in g.iterrows():
                    rows.append({"model": m, "seed": s, "dimension": dim, "level": k, "WAPE": r.ae / r.y, "rows": r.n})
    T = pd.DataFrame(rows)
    return T.groupby(["model", "dimension", "level"]).agg(WAPE=("WAPE", "mean"), rows=("rows", "first")).reset_index(), \
        pd.Series(dc).value_counts().to_dict()


def truncation_bias(models=MODELS):
    av = available()
    rows = []
    for m in models:
        for s in av.get(m, [])[:1]:
            S = ev.scored(m, s)
            B = S[S["mask"] & S.origin.between(125, 144)]
            ae = (B.yhat - B.y).abs()
            yr26 = B.target_week >= 150                       # week 150 starts 2026-01-04
            rows.append({"model": m, "seed": s, "corr_abs_error_vs_item_coverage": float(np.corrcoef(ae, B.item_coverage.fillna(1))[0, 1]),
                         "bias_all": (B.yhat - B.y).sum() / B.y.sum(),
                         "bias_2026_weeks": (B.yhat - B.y)[yr26].sum() / B.y[yr26].sum(),
                         "bias_2025_weeks": (B.yhat - B.y)[~yr26].sum() / B.y[~yr26].sum()})
    sw = pd.read_parquet(cm.ROOT / "data/processed/store_week.parquet")
    ow = lambda d: d.orders_with_items.sum() / d.orders.sum()     # order-weighted item coverage
    cov = {"train_weeks_1_125": ow(sw[sw.week <= 125]), "test_weeks_126_156": ow(sw[sw.week > 125]),
           "weeks_2026_150_156": ow(sw[sw.week >= 150])}
    return pd.DataFrame(rows), cov


def timing():
    runs = [json.loads(l) for l in open(cm.ROOT / "outputs/logs/runs.jsonl")]
    rows = []
    for r in runs:
        if "summary" in r["run"] or r["run"].startswith(("M2/", "M7/")) or "/seed" in r["run"]:
            rows.append({k: r.get(k) for k in ("run", "time", "best_epoch", "stageA_epochs_run", "stageA_seconds",
                                               "final_seconds", "total_seconds", "fit_seconds", "inference_seconds",
                                               "params", "n_train_final", "best_rounds", "clipped_share")})
    return pd.DataFrame(rows)


def figures(T: pd.DataFrame, models=MODELS):
    fd = cm.out("figures", "x").parent
    av = available()
    B = T[T.view.isin(["B_h1-4", "B_h5-8", "B_h9-12"])]
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, m in enumerate(models):
        d = B[B.model == m].groupby("view").WAPE.mean().reindex(["B_h1-4", "B_h5-8", "B_h9-12"])
        if d.notna().any():
            ax.plot(["1-4", "5-8", "9-12"], d.values, marker="o", color=C[i], lw=2, label=m)
    ax.set_xlabel("horizon bucket (weeks)"); ax.set_ylabel("WAPE (set B, mean over seeds)")
    ax.set_title("Error by horizon", loc="left"); ax.legend(frameon=False, ncol=4, fontsize=8)
    fig.tight_layout(); fig.savefig(fd / "e1_wape_by_horizon.png", dpi=150); plt.close(fig)
    # actual vs predicted, fixed origin 125, four representative series (quartiles of mean volume)
    D = cm.load_level()
    vol = np.nanmean(D["Y"][:, :125], 1)
    reps = [int(np.argsort(vol)[int(q * (len(vol) - 1))]) for q in (0.1, 0.4, 0.7, 0.95)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for ax, sid in zip(axes.ravel(), reps):
        w = np.arange(100, 157)
        ax.plot(w, D["Y"][sid, 99:], color="#1f1f1e", lw=1.5, label="actual")
        for i, m in enumerate(["M1", "M2", "M5", "M6", "M7"]):
            if m in av:
                F = pd.read_parquet(FC / "store_category/E1" / f"{m}__seed{av[m][0]}.parquet")
                f = F[(F.sid == sid) & (F.origin == 125)].sort_values("h")
                ax.plot(125 + f.h, f.yhat, color=C[MODELS.index(m)], lw=1.5, label=m)
                if m == "M7" and "q10" in f:
                    ax.fill_between(125 + f.h, f.q10, f.q90, color=C[6], alpha=0.15, lw=0)
        k = D["keys"].iloc[sid]
        ax.axvline(125.5, color="#6b6a66", ls=":", lw=1)
        ax.set_title(f"{k.store_id} / {k.category_id} (mean {vol[sid]:.1f} units/wk)", loc="left", fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=7, ncol=3)
    fig.suptitle("Actual vs forecast from origin 125 (week 2025-07-13); M7 band = P10-P90", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(fd / "e1_actual_vs_forecast.png", dpi=150); plt.close(fig)
    # residual histograms + ACF of the chain residual (set B, h = 1)
    from statsmodels.tsa.stattools import acf
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, m in enumerate(models):
        if m not in av:
            continue
        S = ev.scored(m, av[m][0]); S = S[S["mask"] & S.origin.between(125, 144)]
        r = (S.y - S.yhat).clip(-30, 30)
        axes[0].hist(r, bins=60, histtype="step", color=C[i], lw=1.4, label=m, density=True)
        S1 = S[S.h == 1].groupby("target_week").apply(lambda d: (d.y - d.yhat).sum())
        if len(S1) > 5:
            axes[1].plot(range(1, 6), acf(S1.values, nlags=5)[1:], marker="o", color=C[i], label=m)
    axes[0].set_title("Residual distribution (clipped at ±30)", loc="left"); axes[0].legend(frameon=False, fontsize=7)
    axes[1].set_title("ACF of the chain h=1 residual", loc="left"); axes[1].set_xlabel("lag (weeks)")
    fig.tight_layout(); fig.savefig(fd / "e1_residuals.png", dpi=150); plt.close(fig)


def shap_outputs():
    import lightgbm as lgb
    import shap
    from src.models.m2_lightgbm import build
    from src.features.assemble import feature_columns
    X = build()
    cols = [c for c in feature_columns(X) if c != "sid"]
    te = X[X.origin.between(125, 144)].sample(5000, random_state=42)
    fd = cm.out("explainability", "x").parent
    m2 = lgb.Booster(model_file=str(cm.ROOT / "models/M2_store_category_E1/model.txt"))
    sv = shap.TreeExplainer(m2).shap_values(te[cols])
    imp = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(fd / "M2_shap_importance.csv", index=False)
    plt.figure(); shap.summary_plot(sv, te[cols], show=False, max_display=20); plt.tight_layout()
    plt.savefig(fd / "M2_shap_summary.png", dpi=150, bbox_inches="tight"); plt.close("all")
    for f in [c for c in ("price_index", "price_pct_change", "promo_line_share", "n_promos_active") if c in cols]:
        plt.figure(); shap.dependence_plot(f, sv, te[cols], show=False, interaction_index=None); plt.tight_layout()
        plt.savefig(fd / f"M2_shap_dependence_{f}.png", dpi=130, bbox_inches="tight"); plt.close("all")
    p = cm.ROOT / "models/M7_corrector_store_category_E1_seed42/model.txt"
    if p.exists():
        m7 = lgb.Booster(model_file=str(p))
        T = pd.read_parquet(FC / "store_category/E1/M6__seed42.parquet")
        te7 = T.merge(X.rename(columns={"horizon": "h"}), on=["sid", "origin", "h"]).sample(5000, random_state=42)
        te7["m6"] = te7.yhat
        f7 = ["h" if c == "horizon" else c for c in cols] + ["m6"]
        sv7 = shap.TreeExplainer(m7).shap_values(te7[f7])
        pd.DataFrame({"feature": f7, "mean_abs_shap": np.abs(sv7).mean(0)}).sort_values("mean_abs_shap", ascending=False) \
            .to_csv(fd / "M7_corrector_shap_importance.csv", index=False)
        plt.figure(); shap.summary_plot(sv7, te7[f7], show=False, max_display=20); plt.tight_layout()
        plt.savefig(fd / "M7_corrector_shap_summary.png", dpi=150, bbox_inches="tight"); plt.close("all")
    return imp


def ablations():
    rows = []
    av_e1, av_ab = available("E1"), available("ablations")
    for m, ss in {**{k: v for k, v in av_ab.items()}}.items():
        for s in ss:
            r = ev.all_metrics(m, s, "ablations"); r = r[r.view == "B"]
            rows.append(r)
    for m in ("M2", "M5", "M6", "M7"):
        for s in av_e1.get(m, []):
            r = ev.all_metrics(m, s, "E1"); rows.append(r[r.view == "B"])
    return pd.concat(rows, ignore_index=True)[["model", "seed", "variant", "WAPE", "MAE", "RMSE", "MASE", "Bias"]]


def seasonal_diagnostic():
    """Descriptive diagnostic (not a model): size of the LSSG STL(52) + ETS(A,A,M) seasonal forecast used by M5 and
    STL-TFT-ETS on set B, its correlation with the M6 (seed 42) residual, and the WAPE if it were added to M6."""
    E = np.load(cm.ROOT / "data/decomposition_cache/store_category_P52_start1_ETS_AAM_bE13.npz")
    j = np.isin(E["origins"], range(125, 145))
    sh = E["Shat"][:, j, :]
    D = cm.load_level()
    Y = np.stack([D["Y"][:, t:t + 12] for t in range(125, 145)], 1)
    ok = ~np.isnan(Y)
    F = pd.read_parquet(FC / "store_category/E1/M6__seed42.parquet")
    m6 = F[F.origin.between(125, 144)].sort_values(["sid", "origin", "h"]).yhat.to_numpy().reshape(len(Y), 20, 12)
    r = Y - m6
    res = {"mean_abs_Shat": float(np.nanmean(np.abs(sh))), "mean_y": float(np.nanmean(Y)),
           "corr_Shat_vs_M6_residual": float(np.corrcoef(sh[ok], r[ok])[0, 1]),
           "WAPE_M6": float(np.nansum(np.abs(r)) / np.nansum(Y)),
           "WAPE_M6_plus_Shat": float(np.nansum(np.abs(Y - np.maximum(m6 + sh, 0))) / np.nansum(Y))}
    json.dump(res, open(cm.out("metrics", "stl52_seasonal_component_diagnostic.json"), "w"), indent=1)
    return res


ABL = [("A1 decomposition: TFT-only (M6) vs STL-TFT-ETS", "M6", 42, "E1", "STL_TFT_ETS", 42, "ablations"),
       ("A1c sample-count control: TFT-only on STL origins vs STL-TFT-ETS", "M6_A1c", 42, "ablations", "STL_TFT_ETS", 42, "ablations"),
       ("A1c: TFT-only all origins (M6) vs TFT-only on STL origins", "M6", 42, "E1", "M6_A1c", 42, "ablations"),
       ("A2 backbone: STL-DCSInformer-ETS (M5) vs STL-TFT-ETS", "M5", 42, "E1", "STL_TFT_ETS", 42, "ablations"),
       ("A3 promotion features (M6): with vs without", "M6", 42, "E1", "M6_A3_no_promotion", 42, "ablations"),
       ("A4 price features (M6): with vs without", "M6", 42, "E1", "M6_A4_no_price", 42, "ablations"),
       ("A5 external features (M6): with vs without", "M6", 42, "E1", "M6_A5_no_external", 42, "ablations"),
       ("A3 promotion features (M2): with vs without", "M2", 42, "E1", "M2_no_promotion", 42, "ablations"),
       ("A4 price features (M2): with vs without", "M2", 42, "E1", "M2_no_price", 42, "ablations"),
       ("A5 external features (M2): with vs without", "M2", 42, "E1", "M2_no_external", 42, "ablations"),
       ("A6 residual correction: M6 vs M7", "M6", 42, "E1", "M7", 42, "E1")]


def ablation_tests():
    """Descriptive inference for the ablations (1 seed, 8): store-cluster bootstrap CI and two-way test, no grades."""
    rows = []
    for name, A, _, va, B, _, vb in ABL:
        sa_all, sb_all = available(va).get(A, []), available(vb).get(B, [])
        seeds = [x for x in sa_all if x in sb_all] or [(sa_all[0], sb_all[0])]
        for x in seeds:
            sa, sb = x if isinstance(x, tuple) else (x, x)
            r = inf.compare(A, sa, B, sb, variant=va, variant_b=vb)
            rows.append({"ablation": name, "seed": sa, **{k: r[k] for k in ("A", "B", "WAPE_A", "WAPE_B", "delta", "ci_lo",
                                                                            "ci_hi", "p_boot", "p_2way", "reliable",
                                                                            "win_rate_origins")}})
    R = pd.DataFrame(rows)
    g = R.groupby("ablation", sort=False)
    S = g[["WAPE_A", "WAPE_B", "delta"]].mean().join(g.delta.std().rename("delta_sd")).join(g.seed.count().rename("n_seeds")) \
        .join(g.apply(lambda d: "consistent sign" if (np.sign(d.delta).nunique() == 1) else "sign differs").rename("direction")) \
        .join(g.apply(lambda d: int(((d.ci_hi < 0) | (d.ci_lo > 0)).sum())).rename("seeds_with_CI_excluding_0"))
    S.reset_index().to_csv(cm.out("statistics", "ablation_summary.csv"), index=False)
    R.to_csv(cm.out("statistics", "ablation_tests.csv"), index=False)
    return R


def run_modes():
    """Measured wall-clock of the executed runs (11.3: run times reported after measurement)."""
    runs = [json.loads(l) for l in open(cm.ROOT / "outputs/logs/runs.jsonl")]
    rows = []
    for r in runs:
        name = r["run"]
        if name.endswith("/summary") or name.startswith("LSSG") or name.startswith("M7/") or name.startswith("M2/") or \
                (name.startswith("M5_") and "/seed" in name):
            secs = r.get("total_seconds") or (float(r.get("decomp_s", 0)) + float(r.get("ets_s", 0)))
            seed = 42 if "seed" not in name else int(re.findall(r"seed(\d+)", name)[0])
            rows.append({"run": name, "seed": seed, "seconds": float(secs or 0)})
    R = pd.DataFrame(rows)
    out = pd.DataFrame([{"mode": "fast (seed 42 of every run)", "hours": R[R.seed == 42].seconds.sum() / 3600},
                        {"mode": "full (all executed runs)", "hours": R.seconds.sum() / 3600}])
    out.to_csv(cm.out("metrics", "run_modes.csv"), index=False)
    return out


def main():
    print(cm.verify_approved())
    od = cm.out("metrics", "x").parent
    T = metric_table()
    T.to_csv(od / "e1_metrics.csv", index=False)
    S = summarise(T); S.to_csv(od / "e1_summary.csv", index=False)
    print(S[S.view == "B"][["model", "n_seeds", "WAPE_mean", "WAPE_sd", "MAE_mean", "RMSE_mean", "MASE_mean", "Bias_mean"]].round(4).to_string())
    R = inference_e1(); R.to_csv(cm.out("statistics", "inference_e1.csv"), index=False)
    print(R[["seed_A", "A", "B", "delta", "ci_lo", "ci_hi", "p_boot_holm", "p_2way_holm", "reliability_ratio", "dm_p",
             "win_rate_origins", "grade_this_seed", "favoured", "grade_final_all_seeds"]].round(4).to_string())
    Bd, dcc = breakdowns(); Bd.to_csv(od / "e1_breakdowns.csv", index=False)
    tb, cov = truncation_bias(); tb.to_csv(od / "truncation_bias.csv", index=False)
    json.dump({"item_coverage_means": cov, "demand_class_counts_store_category": dcc}, open(od / "context.json", "w"), indent=1, default=float)
    A = ablations(); A.to_csv(od / "ablations.csv", index=False)
    print(ablation_tests().round(4).to_string())
    rows = []
    for var, lvl in (("S1", "store_category"), ("S3", "product")):
        t = metric_table(var, lvl)
        if len(t):
            rows.append(t)
    if rows:
        X = pd.concat(rows); X.to_csv(od / "s1_s3_metrics.csv", index=False)
        XB = X[X.view == "B"]
        g = XB.groupby(["variant", "level", "model"])
        SS = g[["WAPE", "MAE", "RMSE", "Bias"]].mean().join(g.WAPE.std().rename("WAPE_sd")).join(g.seed.nunique().rename("n_seeds")).reset_index()
        e1 = S[S.view == "B"].set_index("model").WAPE_mean
        SS["WAPE_E1_main_run"] = np.where(SS.variant == "S1", SS.model.map(e1), np.nan)
        SS.to_csv(od / "s1_s3_summary.csv", index=False)
        print(SS.round(4).to_string())
    timing().to_csv(od / "timing.csv", index=False)
    print(run_modes())
    figures(T)
    print(seasonal_diagnostic())
    shap_outputs()
    print(cm.verify_approved())


if __name__ == "__main__":
    main()
