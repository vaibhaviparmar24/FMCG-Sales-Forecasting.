"""Phase 5 - Step 2: cleaned tables, weekly panels and zero/missing classification.

Implements the frozen methodology (docs/Methodology_v5_FROZEN.md), sections 3.1-3.6:
  * Sunday-Saturday weeks, week 1 = 2023-02-26 ... week 156 = 2026-02-15
  * store activity starts at the store's first recorded order (pre-activity weeks -> no row)
  * target = units from item-observed orders only (item-less orders are never counted as zero)
  * zero classification with the Jeffreys upper bound q^U, N_s >= 100, P_absent_L >= 0.80
  * frozen 80:20 chronological split (train weeks 1-125, test weeks 126-156), folds, ramp-up flag

Outputs
  data/interim/   cleaned tables (Parquet) + orders_missing_items.csv
  data/processed/ store_week.parquet, panel_store_category.parquet (PRIMARY),
                  panel_store_product.parquet (analysis only), panel_product.parquet (secondary),
                  product_eligibility.csv, q_estimates_*.parquet

Run from the project root:   python -m src.data.build_panels
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from scipy.stats import beta

from src.data.load_validate import load_raw
from src.utils.config import ROOT, load_config

# Class codes used in every panel (column `zclass`)
CLASSES = {
    0: "observed",                              # y > 0, no item-less orders that store-week
    1: "observed_lower_bound",                   # y > 0, but k >= 1 item-less orders -> value is a lower bound
    2: "probable_zero",                         # y = 0, store has orders, k = 0 or P_absent_L >= 0.80
    3: "uncertain_zero_missing_items",          # y = 0, k >= 1, P_absent_L < 0.80  -> MISSING (not zero)
    4: "insufficient_support_zero",             # y = 0, N_s < 100                  -> MISSING (not zero)
    5: "possible_interruption_unknown_cause",   # store had no orders at all that week -> 0, flagged
}
MISSING_CLASSES = (3, 4)


def week_of(dates: pd.Series, first: str) -> pd.Series:
    """Project week index of each date (Sunday-Saturday weeks, week 1 starts `first`)."""
    return ((dates.dt.normalize() - pd.Timestamp(first)).dt.days // 7 + 1).astype("int16")


def add_split_columns(df: pd.DataFrame, cfg: dict, week_col: str = "week") -> pd.DataFrame:
    """Frozen chronological split + validation-fold and ramp-up flags (methodology 3.1)."""
    cal, w = cfg["calendar"], df[week_col]
    df["split"] = np.where(w <= cal["train_weeks"][1], "train", "test")
    df["valid_fold"] = np.int8(0)
    for i, f in enumerate(cal["validation_folds"], start=1):
        df.loc[w.between(*f["valid"]), "valid_fold"] = i
    df["ramp_up"] = (w <= cal["ramp_up_weeks"][1]).astype("int8")
    return df


def jeffreys_upper(n: np.ndarray, N: np.ndarray, quantile: float) -> np.ndarray:
    """Jeffreys upper bound of a binomial proportion n/N (defined and > 0 even when n = 0)."""
    return beta.ppf(quantile, n + 0.5, N - n + 0.5)


# ---------------------------------------------------------------------------------------------
def build_clean_tables(cfg: dict) -> dict[str, pd.DataFrame]:
    """Load raw files, add week indices and flags, save cleaned tables to data/interim."""
    first = cfg["calendar"]["first_week_start"]
    interim = ROOT / cfg["paths"]["interim"]
    interim.mkdir(parents=True, exist_ok=True)
    t = {n: load_raw(n, cfg) for n in ["CATEGORY", "CHANNEL", "MARKETING_CHANNEL", "PRODUCT", "STORE", "PROMOTION",
                                         "PRICE_CHANGE", "CUSTOMER", "EXTERNAL_FACTOR", "SUPPORT_TICKET",
                                         "CAMPAIGN_TOUCH", "ORDER", "ORDER_ITEM", "SESSION"]}

    # --- orders: week index, has_items (truncation), audit flags (kept, never dropped)
    o = t["ORDER"].rename(columns={"year": "iso_year", "week": "iso_week"})
    o["week"] = week_of(o.order_date, first)
    o["has_items"] = o.order_id.isin(t["ORDER_ITEM"].order_id)
    o = o.merge(t["CUSTOMER"][["customer_id", "signup_date"]], on="customer_id", how="left")
    o["flag_before_signup"] = o.order_date < o.signup_date
    # identical on every ORIGINAL column except order_id (audit: 2,077 rows); kept, only flagged
    raw_cols = ["customer_id", "order_date", "store_id", "channel_id", "payment_type", "iso_year", "iso_week"]
    o["flag_identical_except_id"] = o.duplicated(raw_cols, keep=False)
    o = o.drop(columns=["signup_date"])
    o = add_split_columns(o, cfg)
    o.to_parquet(interim / "orders.parquet", index=False)

    # --- orders without any item rows (ORDER_ITEM truncation): listed, never treated as zero sales
    miss = o.loc[~o.has_items, ["order_id", "customer_id", "store_id", "channel_id", "order_date", "week", "split"]]
    miss.sort_values(["week", "store_id", "order_id"]).to_csv(interim / "orders_missing_items.csv", index=False)

    # --- order lines: item rows joined with order, product and category (one row per item line)
    lines = (t["ORDER_ITEM"]
             .merge(o[["order_id", "store_id", "channel_id", "customer_id", "week"]], on="order_id", how="inner")
             .merge(t["PRODUCT"][["product_id", "category_id"]], on="product_id", how="left"))
    lines["has_promo"] = lines.promo_id.notna()
    lines.to_parquet(interim / "order_lines.parquet", index=False)

    # --- promotions: start/end as project weeks (chain-wide; no store/product scope exists)
    p = t["PROMOTION"].copy()
    p["start_week"], p["end_week"] = week_of(p.start_date, first), week_of(p.end_date, first)
    p.to_parquet(interim / "promotions.parquet", index=False)

    # --- price changes: ISO (year, week) -> Monday of that ISO week -> project week containing it.
    # Rows before week 1 keep negative / zero week indices: they are needed for forward-filling.
    pc = t["PRICE_CHANGE"].copy()
    pc["iso_monday"] = pd.to_datetime(pc.year.astype(str) + "-W" + pc.week.astype(str).str.zfill(2) + "-1",
                                      format="%G-W%V-%u")
    pc["effective_week"] = week_of(pc.iso_monday, first)
    pc.sort_values(["product_id", "effective_week"]).to_parquet(interim / "price_changes.parquet", index=False)

    # --- external factors: one row per store-week (complete grid, audited)
    e = t["EXTERNAL_FACTOR"].copy()
    e["week"] = week_of(e.factor_date, first)
    e.to_parquet(interim / "external_weekly.parquet", index=False)

    # --- customer-level sources (used only for descriptive root-cause analysis, methodology V5-C1)
    s = t["SESSION"].copy(); s["week"] = week_of(s.session_start, first)
    s.to_parquet(interim / "sessions.parquet", index=False)
    c = t["CAMPAIGN_TOUCH"].copy(); c["week"] = week_of(c.touch_date, first)
    c.to_parquet(interim / "campaign_touch.parquet", index=False)
    st = t["SUPPORT_TICKET"].copy(); st["week"] = week_of(st.created_date, first)
    st.to_parquet(interim / "support_tickets.parquet", index=False)
    t["CUSTOMER"].to_parquet(interim / "customers.parquet", index=False)

    # --- dimensions
    t["STORE"].to_parquet(interim / "dim_store.parquet", index=False)
    t["PRODUCT"].merge(t["CATEGORY"], on="category_id").to_parquet(interim / "dim_product.parquet", index=False)
    t["CHANNEL"].to_parquet(interim / "dim_channel.parquet", index=False)
    t["MARKETING_CHANNEL"].to_parquet(interim / "dim_marketing_channel.parquet", index=False)
    return {"orders": o, "lines": lines, "store": t["STORE"], "product": t["PRODUCT"], "category": t["CATEGORY"]}


# ---------------------------------------------------------------------------------------------
def build_store_week(o: pd.DataFrame, lines: pd.DataFrame, stores: pd.Series, cfg: dict) -> pd.DataFrame:
    """Store-week grid (140 x 156): orders, item coverage, k, activity status."""
    W = cfg["calendar"]["n_weeks"]
    grid = pd.MultiIndex.from_product([stores, np.arange(1, W + 1, dtype="int16")], names=["store_id", "week"])
    g = o.groupby(["store_id", "week"])
    sw = pd.DataFrame(index=grid)
    sw["orders"] = g.size()
    sw["orders_with_items"] = g.has_items.sum()
    sw["units_observed"] = lines.groupby(["store_id", "week"]).quantity.sum()
    sw = sw.fillna(0).astype({"orders": "int32", "orders_with_items": "int32", "units_observed": "int32"})
    sw["k_missing_item_orders"] = (sw.orders - sw.orders_with_items).astype("int32")
    sw["item_coverage"] = np.where(sw.orders > 0, sw.orders_with_items / sw.orders.where(sw.orders > 0), np.nan)
    sw = sw.reset_index()
    first = o.groupby("store_id").week.min().rename("first_active_week")
    sw = sw.merge(first, on="store_id")
    sw["pre_activity"] = sw.week < sw.first_active_week
    sw["store_week_no_orders"] = (~sw.pre_activity) & (sw.orders == 0)
    sw["all_zero_with_orders"] = (~sw.pre_activity) & (sw.orders > 0) & (sw.units_observed == 0)
    return add_split_columns(sw, cfg)


def estimate_q(o: pd.DataFrame, lines: pd.DataFrame, key: str, stores, items, cfg: dict,
               weeks: tuple[int, int]) -> pd.DataFrame:
    """N_s, n_{s,x}, q_hat and Jeffreys q^U from item-observed orders in the given TRAINING weeks."""
    zr = cfg["zero_rules"]
    lo, hi = weeks
    obs = o[o.has_items & o.week.between(lo, hi)]
    N = obs.groupby("store_id").size().reindex(stores, fill_value=0)
    ln = lines[lines.week.between(lo, hi)]
    n = ln.groupby(["store_id", key]).order_id.nunique()
    q = pd.DataFrame(index=pd.MultiIndex.from_product([stores, items], names=["store_id", key]))
    q["n"] = n.reindex(q.index, fill_value=0).astype("int32")
    q["N_s"] = N.reindex(q.index.get_level_values(0)).to_numpy().astype("int32")
    q["q_hat"] = np.where(q.N_s > 0, q.n / q.N_s.where(q.N_s > 0), np.nan)
    q["q_upper"] = jeffreys_upper(q.n.to_numpy(), q.N_s.to_numpy(), zr["q_upper_quantile"])
    return q.reset_index()


def classify_dense(U: np.ndarray, k: np.ndarray, orders: np.ndarray, active: np.ndarray,
                   qU: np.ndarray, N_s: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised zero classification on dense arrays.

    U: units [store, item, week]; k, orders, active: [store, week]; qU: [store, item]; N_s: [store].
    Returns (zclass codes with -1 = pre-activity, P_absent_L)."""
    zr = cfg["zero_rules"]
    kk = k[:, None, :].astype(float)
    P = (1.0 - qU[:, :, None]) ** kk                          # conservative absence probability
    act = active[:, None, :]
    no_orders = (orders == 0)[:, None, :]
    pos = U > 0
    low_support = (N_s < zr["min_store_support_orders"])[:, None, None]
    probable = (kk == 0) | (P >= zr["p_absent_threshold"])
    z = np.select(
        [~act, act & no_orders, act & pos & (kk == 0), act & pos & (kk > 0),
         act & ~pos & low_support, act & ~pos & probable, act & ~pos],
        [-1, 5, 0, 1, 4, 2, 3], default=-9).astype("int8")
    assert not (z == -9).any(), "unclassified cell"
    return z, P


def dense_to_long(U, z, P, stores, items, key, weeks, k, extra: dict | None = None) -> pd.DataFrame:
    """Convert dense arrays to a long panel, dropping pre-activity cells (zclass = -1)."""
    S, I, W = U.shape
    keep = z.reshape(-1) >= 0
    si, ii, wi = np.meshgrid(np.arange(S), np.arange(I), np.arange(W), indexing="ij")
    df = pd.DataFrame({
        "store_id": pd.Categorical.from_codes(si.reshape(-1)[keep], stores),
        key: pd.Categorical.from_codes(ii.reshape(-1)[keep], items),
        "week": weeks[wi.reshape(-1)[keep]].astype("int16"),
        "y_obs": U.reshape(-1)[keep].astype("int32"),
        "zclass": z.reshape(-1)[keep],
        "k_missing_item_orders": np.broadcast_to(k[:, None, :], U.shape).reshape(-1)[keep].astype("int16"),
        "p_absent_lower": P.reshape(-1)[keep].astype("float32"),
    })
    df["zclass_label"] = pd.Categorical(df.zclass.map(CLASSES))
    df["y"] = df.y_obs.astype("float32").where(~df.zclass.isin(MISSING_CLASSES))    # target: NaN = missing
    df["is_missing"] = df.zclass.isin(MISSING_CLASSES)
    df["lower_bound"] = df.zclass.eq(1)
    df["store_week_no_orders"] = df.zclass.eq(5)
    for col, arr in (extra or {}).items():
        df[col] = arr.reshape(-1)[keep]
    return df


def build_panels(cfg: dict | None = None, verbose: bool = True) -> dict:
    cfg = cfg or load_config()
    proc = ROOT / cfg["paths"]["processed"]
    proc.mkdir(parents=True, exist_ok=True)
    t = build_clean_tables(cfg)
    o, lines = t["orders"], t["lines"]
    stores = sorted(t["store"].store_id)
    products = sorted(t["product"].product_id)
    cats = sorted(t["category"].category_id)
    W = cfg["calendar"]["n_weeks"]
    weeks = np.arange(1, W + 1)
    tr = tuple(cfg["calendar"]["train_weeks"])

    sw = build_store_week(o, lines, stores, cfg)
    sw.to_parquet(proc / "store_week.parquet", index=False)
    swi = sw.set_index(["store_id", "week"])
    k = swi.k_missing_item_orders.unstack().reindex(index=stores, columns=weeks).to_numpy()
    orders = swi.orders.unstack().reindex(index=stores, columns=weeks).to_numpy()
    active = (~swi.pre_activity).unstack().reindex(index=stores, columns=weeks).to_numpy()
    all_zero_store = swi.all_zero_with_orders.unstack().reindex(index=stores, columns=weeks).to_numpy()

    out = {"store_week": sw}
    for key, items, name in (("category_id", cats, "store_category"), ("product_id", products, "store_product")):
        q = estimate_q(o, lines, key, stores, items, cfg, tr)
        q.to_parquet(proc / f"q_estimates_{name}.parquet", index=False)
        qU = q.pivot(index="store_id", columns=key, values="q_upper").reindex(index=stores, columns=items).to_numpy()
        N_s = q.groupby("store_id").N_s.first().reindex(stores).to_numpy()
        units = lines.groupby(["store_id", key, "week"]).quantity.sum()
        U = np.zeros((len(stores), len(items), W), dtype=np.int32)
        idx = units.index
        U[pd.Index(stores).get_indexer(idx.get_level_values(0)),
          pd.Index(items).get_indexer(idx.get_level_values(1)),
          idx.get_level_values(2).to_numpy() - 1] = units.to_numpy()
        z, P = classify_dense(U, k, orders, active, qU, N_s, cfg)
        extra = {"store_all_zero_with_orders": np.broadcast_to(all_zero_store[:, None, :], U.shape)}
        df = dense_to_long(U, z, P, stores, items, key, weeks, k, extra)
        # first week with a positive observed sale per series (needed later for demand_freq)
        fs = df[df.y_obs > 0].groupby(["store_id", key], observed=True).week.min().rename("first_sale_week")
        df = df.merge(fs.reset_index(), on=["store_id", key], how="left")
        df = add_split_columns(df, cfg)
        df.to_parquet(proc / f"panel_{name}.parquet", index=False)
        out[name] = df
        out[f"dense_{name}"] = (U, z)
        if verbose:
            print(f"panel_{name}: {len(df):,} rows; classes: {df.zclass_label.value_counts().to_dict()}")

    # --- secondary level: product x week (chain total), derived from the store x product classes
    U, z = out["dense_store_product"]
    act_sp = z >= 0
    y_chain = U.sum(axis=0)                                              # [product, week]
    any_missing = (np.isin(z, MISSING_CLASSES) & act_sp).any(axis=0)
    any_lower = ((z == 1)).any(axis=0)
    cls = np.where(y_chain > 0, np.where(any_lower, 1, 0), np.where(any_missing, 3, 2)).astype("int8")
    pw = pd.DataFrame({"product_id": np.repeat(products, W), "week": np.tile(weeks, len(products)).astype("int16"),
                       "y_obs": y_chain.reshape(-1), "zclass": cls.reshape(-1),
                       "n_store_cells_missing": (np.isin(z, MISSING_CLASSES) & act_sp).sum(axis=0).reshape(-1)})
    pw["zclass_label"] = pw.zclass.map(CLASSES)
    pw["y"] = pw.y_obs.astype("float32").where(~pw.zclass.isin(MISSING_CLASSES))
    pw = add_split_columns(pw, cfg)
    pw.to_parquet(proc / "panel_product.parquet", index=False)

    # eligibility (methodology 3.3), TRAINING data only: >= 90% non-zero observed training weeks and
    # first sale at least 52 weeks before the test start (week <= 126 - 52 = 74)
    el = cfg["levels"]["secondary_eligibility"]
    trn = pw[pw.week <= tr[1]]
    obs = trn[trn.y.notna()]
    e = pd.DataFrame({
        "train_weeks_observed": obs.groupby("product_id").size(),
        "train_weeks_nonzero": obs.groupby("product_id").y.apply(lambda s: int((s > 0).sum())),
        "first_sale_week": pw[pw.y_obs > 0].groupby("product_id").week.min(),
    })
    e["nonzero_share_train"] = e.train_weeks_nonzero / e.train_weeks_observed
    test_start = cfg["calendar"]["test_weeks"][0]
    e["history_weeks_before_test"] = test_start - e.first_sale_week
    e["eligible_secondary"] = (e.nonzero_share_train >= el["min_nonzero_train_share"]) & \
                              (e.history_weeks_before_test >= el["min_history_weeks_before_test"])
    e.reset_index().to_csv(proc / "product_eligibility.csv", index=False)
    out["panel_product"], out["eligibility"] = pw, e
    if verbose:
        print(f"panel_product: {len(pw):,} rows; eligible products for the secondary level: "
              f"{int(e.eligible_secondary.sum())} of {len(e)}")
    (proc / "panel_manifest.json").write_text(json.dumps({
        "classes": CLASSES, "missing_classes": list(MISSING_CLASSES),
        "target_column": "y (NaN = missing class; never imputed)",
        "observed_column": "y_obs (units from item-observed orders)",
        "methodology": cfg["project"]["methodology_file"]}, indent=2))
    return out


if __name__ == "__main__":
    build_panels()
