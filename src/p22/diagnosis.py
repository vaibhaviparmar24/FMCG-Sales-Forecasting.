"""Phase 22 Step 1 - ENS21 error diagnosis on VALIDATION forecasts only (fold 3: origins 113-124, targets 114-125).
Descriptors use weeks <= 113 (fold-3 training end). Run: python -m src.p22.diagnosis -> outputs/p22/diagnosis/*"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.models import common as cm
from src.p22.common import FC, P, attach, fold_frame, group_table, log, metrics, series_profile, SEEDS

O = P / "diagnosis"
O.mkdir(exist_ok=True)


def main():
    F = pd.concat([fold_frame(pd.read_parquet(FC / "P21_validation" / f"ENS21__seed{s}.parquet"), 3).assign(seed=s) for s in SEEDS])
    F = attach(F)
    prof = series_profile(113)
    F = F.merge(prof, on="sid", how="left")
    F["hgroup"] = pd.cut(F.h, [0, 4, 8, 12], labels=["h1-4", "h5-8", "h9-12"]).astype(str)
    sw = pd.read_parquet(cm.ROOT / "data/processed/store_week.parquet", columns=["store_id", "week", "item_coverage"])
    sw["store_id"] = sw.store_id.astype(str)
    F = F.merge(sw.rename(columns={"week": "target_week"}), on=["store_id", "target_week"], how="left")
    F["coverage_band"] = pd.cut(F.item_coverage, [0, 0.9, 0.95, 0.99, 1.0001], labels=["<0.90", "0.90-0.95", "0.95-0.99", ">=0.99"]).astype(str)
    zb = pd.cut(F.zero_share, [-0.001, 0, 0.05, 0.15, 1], labels=["0%", "0-5%", "5-15%", ">15%"]).astype(str)
    F["zero_share_band"] = zb
    F["max_zero_run_band"] = pd.cut(F.max_zero_run, [-1, 0, 1, 3, 200], labels=["0", "1", "2-3", ">=4"]).astype(str)

    overall = pd.DataFrame([{"seed": s, **metrics(F[F.seed == s])} for s in SEEDS] + [{"seed": "mean", **metrics(F)}])
    overall.to_csv(O / "overall.csv", index=False)
    M = F.groupby(["sid", "origin", "h"], as_index=False).agg(yhat=("yhat", "mean"), y=("y", "first"))  # seed-mean forecast
    M = M.merge(F.drop_duplicates(["sid", "origin", "h"]).drop(columns=["yhat", "seed"]), on=["sid", "origin", "h", "y"])
    tabs = {}
    for by in ["store_id", "category_id", "hgroup", "volume_tercile", "demand_class", "zero_share_band", "max_zero_run_band", "coverage_band"]:
        t = group_table(M, by).sort_values("abs_error_share", ascending=False)
        t.to_csv(O / f"by_{by}.csv", index=False)
        tabs[by] = t
    ser = group_table(M, "sid").merge(prof, on="sid").merge(
        cm.load_level()["keys"][["sid", "store_id", "category_id"]].astype({"store_id": str, "category_id": str}), on="sid")
    ser.sort_values("abs_error_share", ascending=False).to_csv(O / "by_series.csv", index=False)

    # concentration of absolute error vs volume
    def conc(t, frac):
        t = t.sort_values("abs_error_share", ascending=False)
        k = max(1, int(round(len(t) * frac)))
        return float(t.abs_error_share.head(k).sum()), float(t.actual_share.head(k).sum())
    concen = []
    for lab, t in (("stores", tabs["store_id"]), ("series", ser)):
        for frac in (0.05, 0.10, 0.20):
            e, v = conc(t, frac)
            concen.append({"unit": lab, "top_fraction": frac, "abs_error_share": e, "actual_share_of_same_units": v})
    pd.DataFrame(concen).to_csv(O / "error_concentration.csv", index=False)
    st = tabs["store_id"]
    cat = tabs["category_id"]
    # correlates of series WAPE (Spearman)
    cor = []
    for c in ["mean_units", "zero_share", "max_zero_run", "adi", "cv", "history_weeks", "missing_share"]:
        ok = ser[c].notna() & np.isfinite(ser.WAPE)
        r, p = spearmanr(ser.loc[ok, c], ser.loc[ok, "WAPE"])
        cor.append({"descriptor": c, "spearman_rho_with_series_WAPE": r, "p_value": p})
    pd.DataFrame(cor).to_csv(O / "series_wape_correlates.csv", index=False)
    # residual persistence: per-series mean residual, origins 113-118 (targets <= 119) vs origins 119-124 (targets 120-125)
    a = M[(M.origin <= 118) & (M.target_week <= 119)].assign(e=lambda d: d.yhat - d.y).groupby("sid").e.mean()
    b = M[M.origin >= 119].assign(e=lambda d: d.yhat - d.y).groupby("sid").e.mean()
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    sa = M[(M.origin <= 118) & (M.target_week <= 119)].assign(e=lambda d: d.yhat - d.y).groupby("store_id").e.mean()
    sb = M[M.origin >= 119].assign(e=lambda d: d.yhat - d.y).groupby("store_id").e.mean()
    persist = {"series_mean_residual_corr_halves": float(np.corrcoef(j.a, j.b)[0, 1]),
               "store_mean_residual_corr_halves": float(np.corrcoef(sa, sb.reindex(sa.index))[0, 1])}
    # poisson noise floor on the same rows (rate = series mean of these validation actuals; illustrative bound)
    rng = np.random.default_rng(0)
    lam = M.groupby("sid").y.transform("mean").to_numpy()
    sim = rng.poisson(lam)
    floor = float(np.abs(sim - lam).sum() / sim.sum())
    oracle = float((M.y - M.groupby("sid").y.transform("mean")).abs().sum() / M.y.sum())
    info = {"overall_mean_over_seeds": overall.iloc[-1].to_dict(), "validation_rows_per_seed": int(len(F) / 3),
            "worst_stores_by_abs_error_share": st.head(5)[["store_id", "WAPE", "abs_error_share", "actual_share", "Bias"]].round(4).to_dict("records"),
            "categories": cat[["category_id", "WAPE", "abs_error_share", "actual_share", "Bias"]].round(4).to_dict("records"),
            "concentration": concen, "residual_persistence": persist,
            "poisson_noise_floor_wape_same_rows": floor, "oracle_series_mean_wape_same_rows": oracle}
    log("diagnosis", info)
    pd.set_option("display.width", 220)
    for k, t in tabs.items():
        print("\n##", k); print(t.head(12).round(4).to_string(index=False))
    print(pd.DataFrame(cor).round(3)); print(pd.DataFrame(concen).round(3)); print(persist, floor, oracle)


if __name__ == "__main__":
    print(cm.verify_approved()); main(); print(cm.verify_approved())
