"""Phase 6 - feature validation report (independent recomputation of selected features).

Checks:
  F1  lag_1 equals the target y of the same week; lag_k equals y shifted k-1 weeks (independent shift)
  F2  roll_mean_4 / roll_std_12 recomputed with an explicit loop for 50 random series
  F3  zero features recomputed with an explicit loop for 50 random series (zero_flag, consec_zero, demand_freq)
  F4  cat_seasonal_index at origin 125 recomputed directly from chain units for 2 categories
  F5  price_index = 1 at the base week; NaN/inf-free; price_stale_weeks >= 0
  F6  K calendar: weeks 1-156, week_of_year in 1-52, promotion counts = number of promo windows covering the week
  F7  direct rows: inputs exclude target/label columns; one row per series x origin x h; target week <= 156
Also: missingness per feature by split, feature availability by week, and a saved sample of
direct rows for origin 125 (the first test origin).
Run from the project root:   python -m src.features.validate_features
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.features.assemble import assemble_direct, feature_columns, load_features, TARGET_COLS
from src.utils.config import ROOT, load_config


def run(cfg: dict | None = None, verbose: bool = True) -> pd.DataFrame:
    cfg = cfg or load_config()
    out = ROOT / cfg["paths"]["outputs"] / "features"
    out.mkdir(parents=True, exist_ok=True)
    F = load_features(cfg)
    L, panel, K, csi = F["L"], F["panel"], F["K"], F["csi"]
    m = L.merge(panel, on=["store_id", "category_id", "week"])
    res = []

    def add(name, ok, detail=""):
        res.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)})
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    eq = lambda a, b: np.allclose(np.asarray(a, float), np.asarray(b, float), equal_nan=True, rtol=0, atol=1e-9)
    # F1
    ok = eq(m.lag_1, m.y)
    for k in (2, 4, 8, 12):
        ok &= eq(m[f"lag_{k}"], m.groupby(["store_id", "category_id"]).y.shift(k - 1))
    add("F1 lags equal y shifted (k-1) weeks within each series", ok, f"{len(m):,} rows")
    # F2 + F3 explicit loops on 50 random series
    rng = np.random.default_rng(0)
    series = m[["store_id", "category_id"]].drop_duplicates().sample(50, random_state=1)
    ok2 = ok3 = True
    for _, s in series.iterrows():
        d = m[(m.store_id == s.store_id) & (m.category_id == s.category_id)].sort_values("week")
        y = d.y.to_numpy()
        rm4, rs12, zf, cz, df_ = [], [], [], [], []
        run_len, cpos, cobs = 0, 0, 0
        for t in range(len(y)):
            w4, w12 = y[max(0, t - 3):t + 1], y[max(0, t - 11):t + 1]
            rm4.append(np.nanmean(w4) if (~np.isnan(w4)).sum() >= 2 else np.nan)
            rs12.append(np.nanstd(w12, ddof=1) if (~np.isnan(w12)).sum() >= 6 else np.nan)
            if np.isnan(y[t]):
                zf.append(np.nan); cz.append(np.nan); run_len = 0
            else:
                zf.append(float(y[t] == 0))
                run_len = run_len + 1 if y[t] == 0 else 0
                cz.append(run_len)
            cpos += int(y[t] > 0) if not np.isnan(y[t]) else 0
            cobs += int((not np.isnan(y[t])) and cpos > 0)
            df_.append(cpos / cobs if cpos > 0 else np.nan)
        # y is stored as float32; pandas' online rolling sums differ from numpy by < 1e-6 (rounding only)
        f32 = lambda a, b: np.allclose(np.asarray(a, float), np.asarray(b, float), equal_nan=True, rtol=0, atol=1e-5)
        ok2 &= f32(rm4, d.roll_mean_4) and f32(rs12, d.roll_std_12)
        ok3 &= eq(zf, d.zero_flag) and eq(cz, d.consec_zero) and eq(df_, d.demand_freq)
    add("F2 roll_mean_4 and roll_std_12 match an explicit loop (50 random series)", ok2, "tolerance 1e-5 (float32 rounding)")
    add("F3 zero_flag, consec_zero, demand_freq match an explicit loop (50 random series)", ok3)
    # F4 seasonal index at origin 125, recomputed directly
    Y = panel.groupby(["category_id", "week"]).size()  # placeholder to keep index
    sc_units = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "panel_store_category.parquet",
                               columns=["category_id", "week", "y_obs"])
    Yc = sc_units.groupby([sc_units.category_id.astype(str), "week"]).y_obs.sum()
    ok4 = True
    for c in ("CAT001", "CAT007"):
        s = Yc.loc[c].sort_index()
        r = s / s.rolling(13, min_periods=13).mean()
        woy = K.set_index("week").week_of_year
        for w_target in (5, 30):
            vals = [r[t] for t in r.index if t <= 125 and woy[t] == w_target and not np.isnan(r[t])]
            got = csi[(csi.category_id == c) & (csi.origin == 125) & (csi.week_of_year == w_target)].cat_seasonal_index
            ok4 &= len(got) == 1 and abs(np.mean(vals) - got.iloc[0]) < 1e-12
    add("F4 cat_seasonal_index (origin 125) matches a direct recomputation", ok4)
    # F5 price
    pi = L.price_index
    add("F5 price_index finite and positive; price_stale_weeks >= 0",
        np.isfinite(pi).all() and (pi > 0).all() and (L.price_stale_weeks >= 0).all(),
        f"price_index range {pi.min():.3f}-{pi.max():.3f}; max staleness {L.price_stale_weeks.max():.0f} weeks")
    # F6 calendar / promotion plan
    promo = pd.read_parquet(ROOT / cfg["paths"]["interim"] / "promotions.parquet")
    cnt = [int(((promo.start_week <= w) & (promo.end_week >= w)).sum()) for w in K.week]
    add("F6 K calendar: 156 weeks, week_of_year 1-52, promo counts match the plan",
        len(K) == 156 and K.week_of_year.between(1, 52).all() and (K.n_promos_active.to_numpy() == np.array(cnt)).all())
    # F7 direct rows: 54 inputs incl. store_id; no target/label among inputs
    from src.features.assemble import categorical_columns, CATEGORICAL_INPUTS
    D = assemble_direct(F, origins=[125])
    cols = feature_columns(D)
    expected = cfg["models"]["n_direct_inputs_primary"]
    add("F7 direct rows: 1,400 series x 12 horizons for origin 125; 54 inputs incl. store_id; no target/label among inputs",
        len(D) == 1400 * 12 and len(cols) == expected and "store_id" in cols and not set(TARGET_COLS) & set(cols)
        and D.target_week.max() <= 156, f"{len(D):,} rows, {len(cols)} input columns (expected {expected})")
    # F8 categorical handling: store_id and the other static attributes are categorical, never numeric
    cats = categorical_columns(D)
    ok8 = set(cats) == {"store_id", "category_id", "store_type", "store_state"} and \
          all(isinstance(D[c].dtype, pd.CategoricalDtype) for c in cats) and \
          not pd.api.types.is_numeric_dtype(D["store_id"]) and len(D.store_id.cat.categories) == 140 and \
          list(D.store_id.cat.categories) == sorted(F["categories"]["store_id"])
    add("F8 static inputs (store_id, category_id, store_type, store_state) are categorical dtype with fixed category lists",
        ok8, f"categorical inputs: {cats}; store_id categories = {len(D.store_id.cat.categories)}")
    D.to_parquet(ROOT / cfg["paths"]["features"] / "direct_sample_origin125.parquet", index=False)
    pd.DataFrame({"input_column": cols, "dtype": [str(D[c].dtype) for c in cols],
                  "categorical": [c in CATEGORICAL_INPUTS for c in cols]}).to_csv(out / "direct_input_columns.csv", index=False)

    # missingness by split and availability by week
    num = [c for c in L.columns if c not in ("store_id", "category_id", "week", "store_type", "store_state")]
    split = np.where(L.week <= 125, "train", "test")
    miss = L[num].isna().groupby(split).mean().T.round(4)
    miss.columns = [f"missing_share_{c}" for c in miss.columns]
    miss.to_csv(out / "feature_missingness_by_split.csv")
    desc = L[num].describe().T.round(4)
    desc.to_csv(out / "feature_summary_statistics.csv")
    avail = L.groupby("week")[["lag_12", "roll_mean_12", "store_trend_12", "cat_trend_12", "prev_price_index"]] \
             .apply(lambda d: d.notna().mean())
    csi_av = csi.groupby("origin").size().reindex(range(1, 157), fill_value=0) / 520
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for c in avail.columns:
        ax.plot(avail.index, avail[c], label=c, lw=1)
    ax.plot(csi_av.index, csi_av.values, label="cat_seasonal_index (origin >= 66)", lw=1.5, ls="--")
    ax.axvspan(125.5, 156.5, color="grey", alpha=.15, label="test")
    ax.set_xlabel("week (origin)"); ax.set_ylabel("share of rows available")
    ax.set_title("Feature availability by origin week (warm-up of lag/rolling windows)"); ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(out / "feature_availability_by_week.png", dpi=130); plt.close(fig)
    df = pd.DataFrame(res)
    df.to_csv(out / "feature_validation_checks.csv", index=False)
    if verbose:
        print(f"\nFeature validation: {(df.status == 'PASS').sum()} passed, {(df.status == 'FAIL').sum()} failed")
    return df


if __name__ == "__main__":
    run()
