"""Phase 6 - feature engineering, groups A-G (frozen methodology Section 4).

Two availability classes (methodology 4):
  L (lagged-only): row for week t holds values computed ONLY from data in weeks <= t.
                   When week t is used as forecast origin t0, these are the origin features.
  K (known-future): calendar facts and the planned promotion calendar for the TARGET week,
                   plus cat_seasonal_index, which is computed from data <= t0 (origin-dependent).

Every function receives a data dict that may be truncated at some week; the leakage test
(src/features/leakage_test.py) recomputes everything from truncated / future-poisoned data
and checks the values are identical.

Outputs (data/features/):
  L_store_category.parquet   L features, one row per store x category x week (origin)
  L_product.parquet          L features, one row per product x week (secondary level)
  K_calendar.parquet         calendar + chain-wide promotion calendar, one row per week
  K_store_holiday.parquet    is_holiday per store x week (regional holidays, known in advance)
  K_product_holiday.parquet  share of stores on holiday per week (product level)
  cat_seasonal_index.parquet category x origin x week-of-year seasonal index (computed <= origin)
  feature_dictionary.csv     name, group, class, formula, source

Run from the project root:   python -m src.features.build_features
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import ROOT, load_config

EPS = 1e-6


# ------------------------------------------------------------------------------ data access
def load_inputs(cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    """Load the Phase 5 outputs needed for features (nothing from raw files)."""
    cfg = cfg or load_config()
    P, I = ROOT / cfg["paths"]["processed"], ROOT / cfg["paths"]["interim"]
    sc = pd.read_parquet(P / "panel_store_category.parquet",
                         columns=["store_id", "category_id", "week", "y_obs", "y", "zclass"])
    pw = pd.read_parquet(P / "panel_product.parquet", columns=["product_id", "week", "y_obs", "y", "zclass"])
    for df in (sc,):
        df["store_id"], df["category_id"] = df.store_id.astype(str), df.category_id.astype(str)
    return {
        "sc": sc, "pw": pw,
        "sw": pd.read_parquet(P / "store_week.parquet", columns=["store_id", "week", "orders", "units_observed", "pre_activity"]),
        "lines": pd.read_parquet(I / "order_lines.parquet",
                                 columns=["store_id", "product_id", "category_id", "week", "quantity", "item_discount", "has_promo"]),
        "price": pd.read_parquet(I / "price_changes.parquet", columns=["product_id", "effective_week", "unit_price"]),
        "ext": pd.read_parquet(I / "external_weekly.parquet",
                               columns=["store_id", "week", "is_holiday", "temp_c", "rainfall_mm", "trend_index", "cpi_index"]),
        "promo": pd.read_parquet(I / "promotions.parquet", columns=["promo_id", "promo_type", "start_week", "end_week", "discount_value"]),
        "store": pd.read_parquet(I / "dim_store.parquet"),
        "product": pd.read_parquet(I / "dim_product.parquet", columns=["product_id", "category_id", "brand"]),
    }


def truncate(data: dict, t_max: int) -> dict:
    """Keep only information observable by the end of week t_max (used by the leakage test).
    Planned information (promotion calendar, store attributes, product attributes) is kept."""
    out = dict(data)
    for k in ("sc", "pw", "sw", "lines", "ext"):
        out[k] = data[k][data[k].week <= t_max].copy()
    out["price"] = data["price"][data["price"].effective_week <= t_max].copy()
    return out


# ------------------------------------------------------------------------------ helpers
def _roll(g, s: str, k: int, fn: str):
    """Rolling statistic over the last k weeks INCLUDING the current week, skipping missing values;
    requires at least half the window observed (methodology 4, V5 rule)."""
    # transform keeps the original row order/index for any number of grouping keys
    return g[s].transform(lambda x: getattr(x.rolling(k, min_periods=k // 2), fn)())


def _slope_over_mean(y: np.ndarray, k: int = 12) -> np.ndarray:
    """OLS slope of the last k values (x = 0..k-1) divided by their mean; NaN if < k/2 observed or mean 0."""
    out = np.full(len(y), np.nan)
    for t in range(len(y)):
        w = y[max(0, t - k + 1): t + 1]
        x = np.arange(len(w), dtype=float)
        m = ~np.isnan(w)
        if m.sum() >= k // 2 and np.nanmean(w) != 0:
            xs, ws = x[m], w[m]
            out[t] = np.polyfit(xs, ws, 1)[0] / ws.mean()
    return out


def history_features(df: pd.DataFrame, keys: list[str], y: str = "y") -> pd.DataFrame:
    """Groups A (lags), B (rolling), C (zero-sales) + missing indicator for one panel.
    df must have one row per series-week, contiguous weeks, sorted. y = target (NaN = missing class)."""
    df = df.sort_values(keys + ["week"]).reset_index(drop=True)
    g = df.groupby(keys, sort=False, observed=True)
    out = df[keys + ["week"]].copy()
    # A. lags: lag_k = y at t0 - (k - 1)   (lag_1 = value of the origin week itself)
    for k in (1, 2, 4, 8, 12):
        out[f"lag_{k}"] = g[y].shift(k - 1)
    # B. rolling level / variability
    for k in (4, 8, 12):
        out[f"roll_mean_{k}"] = _roll(g, y, k, "mean")
    out["roll_std_12"] = _roll(g, y, 12, "std")
    out["volatility_12"] = out.roll_std_12 / (out.roll_mean_12 + EPS)
    # C. zero-sales features
    yv = df[y]
    out["zero_flag"] = np.where(yv.isna(), np.nan, (yv == 0).astype(float))
    is_zero = (yv == 0).astype(float).where(yv.notna())
    out["zero_freq_12"] = is_zero.groupby([df[k] for k in keys], sort=False, observed=True) \
        .transform(lambda x: x.rolling(12, min_periods=6).mean())
    brk = (yv != 0) | yv.isna()                               # a positive OR missing week ends a zero run
    run_id = brk.groupby([df[k] for k in keys], sort=False, observed=True).cumsum()
    run_len = (yv == 0).groupby([df[k] for k in keys] + [run_id], sort=False, observed=True).cumsum()
    out["consec_zero"] = np.where(yv.isna(), np.nan, np.where(yv == 0, run_len, 0.0))
    pos = (yv > 0).astype(int)
    cum_pos = pos.groupby([df[k] for k in keys], sort=False, observed=True).cumsum()
    observed_after_first = (yv.notna() & (cum_pos > 0)).astype(int)
    cum_obs = observed_after_first.groupby([df[k] for k in keys], sort=False, observed=True).cumsum()
    out["demand_freq"] = np.where(cum_pos > 0, cum_pos / cum_obs.where(cum_obs > 0), np.nan)
    out["missing_flag"] = yv.isna().astype("int8")                # data-quality indicator of the origin week
    return out


# ------------------------------------------------------------------------------ chain category series (group F)
def category_chain(data: dict) -> pd.DataFrame:
    """Chain-wide weekly category units (sum of observed units over stores) + F features."""
    Y = data["sc"].groupby(["category_id", "week"]).y_obs.sum().rename("cat_units").reset_index()
    Y = Y.sort_values(["category_id", "week"]).reset_index(drop=True)
    g = Y.groupby("category_id", sort=False)
    Y["cat_trend_12"] = np.concatenate([_slope_over_mean(v.to_numpy(float)) for _, v in g.cat_units])
    m = g.cat_units.rolling(12, min_periods=6).mean().reset_index(level=0, drop=True)
    s = g.cat_units.rolling(12, min_periods=6).std().reset_index(level=0, drop=True)
    Y["cat_volatility_12"] = s / (m + EPS)
    pos = (Y.cat_units > 0).astype(int)
    cum_pos = pos.groupby(Y.category_id).cumsum()
    cum_obs = (cum_pos > 0).astype(int).groupby(Y.category_id).cumsum()   # chain week always observed
    Y["demand_freq_cat"] = np.where(cum_pos > 0, cum_pos / cum_obs.where(cum_obs > 0), np.nan)
    return Y


def week_calendar(weeks: np.ndarray, cfg: dict) -> pd.DataFrame:
    """Calendar of the TARGET week, from the mid-week Wednesday of each Sunday-Saturday week."""
    start = pd.Timestamp(cfg["calendar"]["first_week_start"])
    mid = start + pd.to_timedelta((weeks - 1) * 7 + 3, unit="D")
    iso = mid.isocalendar()
    woy = iso.week.to_numpy().astype(int)
    return pd.DataFrame({"week": weeks, "week_start": start + pd.to_timedelta((weeks - 1) * 7, unit="D"),
                         "week_of_year": woy, "month": mid.month, "quarter": mid.quarter, "year": mid.year,
                         "woy_sin": np.sin(2 * np.pi * woy / 52), "woy_cos": np.cos(2 * np.pi * woy / 52),
                         "ramp_up": (weeks <= cfg["calendar"]["ramp_up_weeks"][1]).astype("int8")})


def cat_seasonal_index(data: dict, cfg: dict) -> pd.DataFrame:
    """cat_seasonal_index(c, t0, woy): mean over past weeks t <= t0 with week-of-year woy of
    r_t = Y_t / trailing-13-week mean of Y (weeks t-12..t). NaN for origins t0 < 66 (methodology 4)."""
    Y = category_chain(data)[["category_id", "week", "cat_units"]]
    cal = week_calendar(np.arange(1, Y.week.max() + 1), cfg)[["week", "week_of_year"]]
    Y = Y.merge(cal, on="week")
    Y["trail13"] = Y.groupby("category_id").cat_units.transform(lambda s: s.rolling(13, min_periods=13).mean())
    Y["r"] = Y.cat_units / Y.trail13
    rows = []
    for c, d in Y.groupby("category_id"):
        d = d.sort_values("week")
        for t0 in range(66, int(d.week.max()) + 1):
            past = d[(d.week <= t0) & d.r.notna()]
            idx = past.groupby("week_of_year").r.mean()
            rows.append(pd.DataFrame({"category_id": c, "origin": t0, "week_of_year": idx.index, "cat_seasonal_index": idx.values}))
    if not rows:   # data ends before origin 66: the index is not yet defined for any origin
        return pd.DataFrame({"category_id": pd.Series(dtype=str), "origin": pd.Series(dtype=int),
                             "week_of_year": pd.Series(dtype=int), "cat_seasonal_index": pd.Series(dtype=float)})
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------------------ price (group G)
def product_price_weekly(data: dict, weeks: np.ndarray) -> pd.DataFrame:
    """Forward-filled unit price per product and week (only change rows with effective_week <= week)."""
    pc = data["price"].sort_values(["product_id", "effective_week"])
    out = []
    for p, d in pc.groupby("product_id"):
        idx = np.searchsorted(d.effective_week.to_numpy(), weeks, side="right") - 1
        price = np.where(idx >= 0, d.unit_price.to_numpy()[np.clip(idx, 0, None)], np.nan)
        last = np.where(idx >= 0, d.effective_week.to_numpy()[np.clip(idx, 0, None)], np.nan)
        first = d.effective_week.iloc[0]
        out.append(pd.DataFrame({"product_id": p, "week": weeks, "price": price, "last_change_week": last, "first_price_week": first}))
    return pd.concat(out, ignore_index=True)


def category_price_index(data: dict, weeks: np.ndarray) -> pd.DataFrame:
    """price_index_t = sum_p w_pt P_pt / sum_p w_pt P_p,b(t) over A(t) = products priced at t.
    w_pt = product's share of chain category units over weeks <= t (expanding);
    b(t) = first week by which every product in A(t) had a price (always <= t)."""
    pp = product_price_weekly(data, weeks).merge(data["product"][["product_id", "category_id"]], on="product_id")
    units = data["lines"].groupby(["product_id", "week"]).quantity.sum().rename("u").reset_index()
    pp = pp.merge(units, on=["product_id", "week"], how="left").fillna({"u": 0})
    pp = pp.sort_values(["product_id", "week"])
    pp["cum_u"] = pp.groupby("product_id").u.cumsum()
    rows = []
    for c, d in pp.groupby("category_id"):
        P = d.pivot(index="week", columns="product_id", values="price").reindex(weeks)
        CU = d.pivot(index="week", columns="product_id", values="cum_u").reindex(weeks)
        FPW = d.groupby("product_id").first_price_week.first()
        LCW = d.pivot(index="week", columns="product_id", values="last_change_week").reindex(weeks)
        idx_vals, stale = [], []
        for t in weeks:
            a = P.loc[t].notna()
            if not a.any() or CU.loc[t, a].sum() == 0:
                idx_vals.append(np.nan)
            else:
                w = CU.loc[t, a] / CU.loc[t, a].sum()
                b = int(FPW[a[a].index].max())                         # first week all of A(t) were priced
                pb = P.loc[b, a] if b in P.index else data_price_at(data, a[a].index, b)
                den = float((w * pb).sum())
                idx_vals.append(float((w * P.loc[t, a]).sum()) / den if den > 0 else np.nan)
            lc = LCW.loc[t]
            stale.append(t - lc.max() if lc.notna().any() else np.nan)
        r = pd.DataFrame({"category_id": c, "week": weeks, "price_index": idx_vals, "price_stale_weeks": stale})
        r["prev_price_index"] = r.price_index.shift(4)
        r["price_pct_change"] = (r.price_index - r.prev_price_index) / r.prev_price_index
        rows.append(r)
    return pd.concat(rows, ignore_index=True)


def data_price_at(data: dict, products, week: int) -> pd.Series:
    """Price of each product at a (possibly pre-week-1) week, from change rows <= week."""
    pc = data["price"][data["price"].product_id.isin(products) & (data["price"].effective_week <= week)]
    return pc.sort_values("effective_week").groupby("product_id").unit_price.last().reindex(products)


# ------------------------------------------------------------------------------ store x category L table
def build_L_store_category(data: dict, cfg: dict) -> pd.DataFrame:
    sc = data["sc"].sort_values(["store_id", "category_id", "week"]).reset_index(drop=True)
    L = history_features(sc, ["store_id", "category_id"])
    weeks = np.arange(1, int(sc.week.max()) + 1)
    # E. store features (from the complete store-week table)
    sw = data["sw"][~data["sw"].pre_activity].sort_values(["store_id", "week"]).reset_index(drop=True)
    gs = sw.groupby("store_id", sort=False)
    E = sw[["store_id", "week"]].copy()
    E["store_units_lag1"] = sw.units_observed.astype(float)
    E["store_roll_mean_4"] = gs.units_observed.rolling(4, min_periods=2).mean().reset_index(level=0, drop=True)
    E["store_active"] = (sw.orders > 0).astype("int8")
    E["store_trend_12"] = np.concatenate([_slope_over_mean(v.to_numpy(float)) for _, v in gs.units_observed])
    zc = sc.assign(z=(sc.y == 0).astype(float).where(sc.y.notna()), o=sc.y.notna().astype(float)) \
           .groupby(["store_id", "week"])[["z", "o"]].sum().reset_index().sort_values(["store_id", "week"])
    gz = zc.groupby("store_id", sort=False)
    zc["store_zero_pct_12"] = (gz.z.rolling(12, min_periods=6).sum().reset_index(level=0, drop=True)
                               / gz.o.rolling(12, min_periods=6).sum().reset_index(level=0, drop=True))
    E = E.merge(zc[["store_id", "week", "store_zero_pct_12"]], on=["store_id", "week"], how="left")
    L = L.merge(E, on=["store_id", "week"], how="left")
    # F. chain category features
    F = category_chain(data).drop(columns="cat_units")
    L = L.merge(F, on=["category_id", "week"], how="left")
    # G. price (category index, as of the origin week)
    L = L.merge(category_price_index(data, weeks), on=["category_id", "week"], how="left")
    # G. realised promotion intensity in this store x category at the origin week
    rp = data["lines"].groupby(["store_id", "category_id", "week"]).agg(
        n_lines=("has_promo", "size"), promo_lines=("has_promo", "sum"), disc=("item_discount", "sum"), qty=("quantity", "sum"))
    rp["promo_line_share"] = rp.promo_lines / rp.n_lines
    rp["mean_discount_per_unit"] = rp.disc / rp.qty
    L = L.merge(rp[["promo_line_share", "mean_discount_per_unit"]].reset_index(), on=["store_id", "category_id", "week"], how="left")
    # G. external factors observed at the origin week (lagged-only)
    L = L.merge(data["ext"][["store_id", "week", "temp_c", "rainfall_mm", "cpi_index", "trend_index"]],
                on=["store_id", "week"], how="left")
    # static attributes
    L = L.merge(data["store"][["store_id", "store_type", "store_state"]], on="store_id", how="left")
    return L.sort_values(["store_id", "category_id", "week"]).reset_index(drop=True)


# ------------------------------------------------------------------------------ product L table (secondary level)
def build_L_product(data: dict, cfg: dict) -> pd.DataFrame:
    pw = data["pw"].sort_values(["product_id", "week"]).reset_index(drop=True)
    L = history_features(pw, ["product_id"])
    weeks = np.arange(1, int(pw.week.max()) + 1)
    L = L.merge(data["product"], on="product_id", how="left")
    F = category_chain(data).drop(columns="cat_units")
    L = L.merge(F, on=["category_id", "week"], how="left")
    pp = product_price_weekly(data, weeks).sort_values(["product_id", "week"])
    pp["prev_price"] = pp.groupby("product_id").price.shift(4)
    pp["price_pct_change"] = (pp.price - pp.prev_price) / pp.prev_price
    pp["price_stale_weeks"] = pp.week - pp.last_change_week
    L = L.merge(pp[["product_id", "week", "price", "prev_price", "price_pct_change", "price_stale_weeks"]],
                on=["product_id", "week"], how="left")
    rp = data["lines"].groupby(["product_id", "week"]).agg(
        n_lines=("has_promo", "size"), promo_lines=("has_promo", "sum"), disc=("item_discount", "sum"), qty=("quantity", "sum"))
    rp["promo_line_share"] = rp.promo_lines / rp.n_lines
    rp["mean_discount_per_unit"] = rp.disc / rp.qty
    L = L.merge(rp[["promo_line_share", "mean_discount_per_unit"]].reset_index(), on=["product_id", "week"], how="left")
    ex = data["ext"].groupby("week")[["temp_c", "rainfall_mm", "cpi_index", "trend_index"]].mean().reset_index()
    L = L.merge(ex, on="week", how="left")
    return L.sort_values(["product_id", "week"]).reset_index(drop=True)


# ------------------------------------------------------------------------------ K tables
def build_K(data: dict, cfg: dict) -> dict[str, pd.DataFrame]:
    weeks = np.arange(1, cfg["calendar"]["n_weeks"] + 1)
    cal = week_calendar(weeks, cfg)
    pr = data["promo"]
    rows = []
    for w in weeks:
        a = pr[(pr.start_week <= w) & (pr.end_week >= w)]
        rows.append({"week": w, "n_promos_active": len(a),
                     "n_pct_off": int((a.promo_type == "PCT_OFF").sum()), "n_flat_off": int((a.promo_type == "FLAT_OFF").sum()),
                     "n_bogo": int((a.promo_type == "BOGO").sum()),
                     "max_pct_discount": float(a.loc[a.promo_type == "PCT_OFF", "discount_value"].max()) if (a.promo_type == "PCT_OFF").any() else 0.0,
                     "max_flat_discount": float(a.loc[a.promo_type == "FLAT_OFF", "discount_value"].max()) if (a.promo_type == "FLAT_OFF").any() else 0.0,
                     "bogo_active": int((a.promo_type == "BOGO").any())})
    K = cal.merge(pd.DataFrame(rows), on="week")
    hol = data["ext"][["store_id", "week", "is_holiday"]].copy()
    hol["is_holiday"] = hol.is_holiday.astype("int8")
    holp = hol.groupby("week").is_holiday.mean().rename("holiday_share_stores").reset_index()
    return {"K_calendar": K, "K_store_holiday": hol, "K_product_holiday": holp}


FEATURE_DICTIONARY = [
    # name, group, class, formula, source
    ("lag_1, lag_2, lag_4, lag_8, lag_12", "A History", "L", "y at t0, t0-1, t0-3, t0-7, t0-11 (NaN if that week is a missing class)", "panel y"),
    ("roll_mean_4, roll_mean_8, roll_mean_12", "B Rolling", "L", "mean of y over the last k weeks incl. t0; missing skipped; >= k/2 observed", "panel y"),
    ("roll_std_12", "B Rolling", "L", "sample std of y over last 12 weeks; >= 6 observed", "panel y"),
    ("volatility_12", "B Rolling", "L", "roll_std_12 / (roll_mean_12 + 1e-6)", "panel y"),
    ("zero_flag", "C Zero-sales", "L", "1[y_t0 = 0]; NaN if missing", "panel y"),
    ("zero_freq_12", "C Zero-sales", "L", "share of zero weeks among observed weeks in last 12; >= 6 observed", "panel y"),
    ("consec_zero", "C Zero-sales", "L", "consecutive zero weeks ending at t0; a positive or missing week stops the run; NaN if y_t0 missing", "panel y"),
    ("demand_freq", "C Zero-sales", "L", "#weeks y>0 in [f, t0] / #observed weeks in [f, t0]; f = first positive week <= t0 (else NaN)", "panel y"),
    ("missing_flag", "C Data quality", "L", "1 if y_t0 is a missing class (past-week indicator, methodology 3.4)", "panel zclass"),
    ("week_of_year, month, quarter, year, woy_sin, woy_cos", "D Time", "K", "calendar of the target week (ISO week of its Wednesday); sin/cos(2*pi*woy/52)", "calendar"),
    ("ramp_up", "D Time", "K", "1 if target week <= 45", "calendar"),
    ("horizon", "D Time", "K", "h = 1..12 (added when the direct table is assembled)", "-"),
    ("store_units_lag1, store_roll_mean_4", "E Store", "L", "store total observed units at t0; 4-week mean (>= 2 observed)", "store_week"),
    ("store_active", "E Store", "L", "1 if the store had orders in week t0", "store_week"),
    ("store_trend_12", "E Store", "L", "OLS slope of store units over last 12 weeks / their mean (>= 6 observed)", "store_week"),
    ("store_zero_pct_12", "E Store", "L", "zero category-weeks / observed category-weeks in the store over last 12 weeks", "panel"),
    ("store_id, category_id, store_type, store_state (product level: category_id, brand)", "E Static", "static (categorical)", "fixed attributes; always pandas category dtype with a fixed category list - never numeric; LightGBM categorical_feature, TFT static categorical", "dim tables"),
    ("cat_trend_12, cat_volatility_12", "F Category", "L", "on chain category units (sum over stores): OLS slope/mean; std/mean over 12 weeks", "panel y_obs"),
    ("demand_freq_cat", "F Category", "L", "demand_freq on the chain category series", "panel y_obs"),
    ("cat_seasonal_index", "F Category", "K (computed <= t0)", "mean over past weeks t<=t0 with the target's week-of-year of Y_t / trailing-13-week mean; NaN for t0 < 66", "panel y_obs"),
    ("price_index", "G Price", "L", "sum_p w_p P_p,t0 / sum_p w_p P_p,b over priced products; w = expanding unit share <= t0; b = first week all were priced", "PRICE_CHANGE, lines"),
    ("prev_price_index, price_pct_change", "G Price", "L", "index at t0-4; (I_t0 - I_t0-4) / I_t0-4", "PRICE_CHANGE"),
    ("price_stale_weeks", "G Price", "L", "t0 - last price-change week of the category's products", "PRICE_CHANGE"),
    ("price, prev_price, price_pct_change, price_stale_weeks (product level)", "G Price", "L", "forward-filled product price at t0; at t0-4; change; staleness", "PRICE_CHANGE"),
    ("n_promos_active, n_pct_off, n_flat_off, n_bogo, max_pct_discount, max_flat_discount, bogo_active", "G Promotion calendar", "K", "chain-wide promotions whose start-end window covers the target week", "PROMOTION"),
    ("promo_line_share, mean_discount_per_unit", "G Realised promotion", "L", "share of item lines with a promo; sum(item_discount)/sum(quantity) at t0", "ORDER_ITEM"),
    ("is_holiday (store) / holiday_share_stores (product)", "G External", "K", "regional holiday flag of the target week", "EXTERNAL_FACTOR"),
    ("temp_c, rainfall_mm, cpi_index, trend_index", "G External", "L", "value at t0 (store; product level: mean over stores)", "EXTERNAL_FACTOR"),
]


def build_all(cfg: dict | None = None, data: dict | None = None, save: bool = True, verbose: bool = True) -> dict:
    cfg = cfg or load_config()
    data = data or load_inputs(cfg)
    res = {"L_store_category": build_L_store_category(data, cfg), "L_product": build_L_product(data, cfg),
           "cat_seasonal_index": cat_seasonal_index(data, cfg)}
    res.update(build_K(data, cfg))
    if save:
        out = ROOT / cfg["paths"]["features"]
        out.mkdir(parents=True, exist_ok=True)
        for k, v in res.items():
            v.to_parquet(out / f"{k}.parquet", index=False)
        pd.DataFrame(FEATURE_DICTIONARY, columns=["feature", "group", "class", "formula", "source"]) \
            .to_csv(out / "feature_dictionary.csv", index=False)
        if verbose:
            for k, v in res.items():
                print(f"{k:<20} {v.shape[0]:>9,} rows x {v.shape[1]:>3} cols")
    return res


if __name__ == "__main__":
    build_all()
