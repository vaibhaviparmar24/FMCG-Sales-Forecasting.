"""Phase 7 - Store-wise zero-sales monitoring (frozen methodology Section 6 and 7.4).

DESCRIPTIVE ANALYSIS ONLY - no forecasting or classification model is trained.
Inputs (approved Phase 5 / Phase 6 outputs only):
  data/processed/store_week.parquet            orders, item coverage, k, units, activity per store-week
  data/processed/panel_store_product.parquet   zero / missing class per store x product x week
  data/features/K_store_holiday.parquet        regional holiday flag per store-week
  configs/config.yaml                          frozen thresholds (zero_sales_analysis.*)

Definitions (methodology 6). Operational details the frozen text leaves open are fixed here BEFORE any
result is produced and logged as D15 in reports/deviations_log.md:
  * trailing window for sudden_drop = the 8 calendar weeks t-8 .. t-1, all inside the store's active
    period (weeks before the first order are not data); evaluated only on weeks WITH orders.
  * robust z uses MAD_8 of the same 8 weeks; if MAD_8 = 0 the z-score is undefined -> no flag.
  * permutation calibration (7.4): the store's active weeks are shuffled as whole rows
    (units, orders, k move together), 20 copies, seed = config seeds[0]; the flag is recomputed exactly
    as on the real data. "Clearly above the null" = the observed count exceeds ALL 20 permuted counts
    (empirical one-sided p = (1 + #perm >= observed) / 21 < 0.05).

Alert categories reported separately (as required):
  A. no_orders                 store had no orders at all in the week (after its first order)
  B. orders_but_no_item_sales  orders exist but every order lacks item rows -> sales unobservable
  C. sudden_drop               heuristic decline flag (calibrated by permutation)
  Evidence class of every alert: "Possible explanation" (an evidence check applies) or
  "Insufficient evidence - cause unknown". No alert ever states a closure or a stock-out.

Run from the project root:   python -m src.analysis.store_monitoring
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import ROOT, load_config, week_start

ALERT_TEXT = "Possible store-level issue or sales interruption."
FORBIDDEN_WORDS = ("closed", "closure", "stock-out", "stockout", "out of stock", "shut")


# --------------------------------------------------------------------------- inputs
def load_inputs(cfg: dict) -> dict[str, pd.DataFrame]:
    P, F = ROOT / cfg["paths"]["processed"], ROOT / cfg["paths"]["features"]
    sw = pd.read_parquet(P / "store_week.parquet")
    sp = pd.read_parquet(P / "panel_store_product.parquet", columns=["store_id", "week", "zclass"])
    sp["store_id"] = sp.store_id.astype(str)
    hol = pd.read_parquet(F / "K_store_holiday.parquet")
    return {"sw": sw, "sp": sp, "hol": hol}


# --------------------------------------------------------------------------- sudden drop (one store)
def sudden_drop_flags(units: np.ndarray, orders: np.ndarray, ratio: float, zthr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """units/orders: the store's ACTIVE weeks in time order. Returns (flag, median8, robust_z).
    flag[t] = orders[t] > 0 and units[t] < ratio*median(units[t-8:t]) and robust z < zthr (MAD > 0)."""
    n = len(units)
    flag = np.zeros(n, bool)
    med = np.full(n, np.nan)
    z = np.full(n, np.nan)
    for t in range(8, n):
        w = units[t - 8:t].astype(float)
        m = np.median(w)
        mad = np.median(np.abs(w - m))
        med[t] = m
        if mad > 0:
            z[t] = (units[t] - m) / (1.4826 * mad)
        flag[t] = orders[t] > 0 and units[t] < ratio * m and mad > 0 and z[t] < zthr
    return flag, med, z


def run_lengths(mask: np.ndarray) -> np.ndarray:
    """Length of the current run of True values ending at each position (0 where False)."""
    out = np.zeros(len(mask), int)
    for i, v in enumerate(mask):
        out[i] = (out[i - 1] + 1 if i else 1) if v else 0
    return out


# --------------------------------------------------------------------------- metrics
def build_metrics(cfg: dict, data: dict) -> pd.DataFrame:
    zc = cfg["zero_sales_analysis"]["store_drop"]
    sw = data["sw"].sort_values(["store_id", "week"]).copy()
    # product-level zero shares per store-week (active weeks with orders only)
    sp = data["sp"]
    g = sp.groupby(["store_id", "week"]).zclass
    cnt = pd.DataFrame({
        "n_products_probable_zero": g.apply(lambda s: int((s == 2).sum())),
        "n_products_missing": g.apply(lambda s: int(s.isin([3, 4]).sum())),
        "n_products_with_sales": g.apply(lambda s: int(s.isin([0, 1]).sum())),
    }).reset_index()
    sw = sw.merge(cnt, on=["store_id", "week"], how="left")
    has_orders = (~sw.pre_activity) & (sw.orders > 0)
    known = sw.n_products_probable_zero + sw.n_products_with_sales
    sw["store_zero_product_pct"] = np.where(has_orders & (known > 0), 100 * sw.n_products_probable_zero / known.where(known > 0), np.nan)
    chain = sw.groupby("week").units_observed.transform("sum")
    sw["store_share_of_chain_pct"] = np.where(~sw.pre_activity, 100 * sw.units_observed / chain, np.nan)
    sw = sw.merge(data["hol"], on=["store_id", "week"], how="left")
    parts = []
    for s, d in sw.groupby("store_id", sort=True):
        d = d.copy()
        act = (~d.pre_activity).to_numpy()
        a = d[act]
        flag, med, z = sudden_drop_flags(a.units_observed.to_numpy(), a.orders.to_numpy(), zc["ratio_to_median8"], zc["robust_z"])
        for col, val in (("sudden_drop", flag), ("trailing_median_8", med), ("robust_z", z)):
            full = np.full(len(d), np.nan if col != "sudden_drop" else False, dtype=object if col == "sudden_drop" else float)
            full[act] = val
            d[col] = full
        d["sudden_drop"] = d.sudden_drop.astype(bool)
        d["consec_no_order_weeks"] = np.where(act, run_lengths(act & (d.orders.to_numpy() == 0)), 0)
        u = d.set_index("week").units_observed
        o = d.set_index("week").orders
        prev = d.week - 52
        d["yoy_ratio"] = [(u[w] / u[p]) if (p in u.index and o.get(p, 0) > 0 and u[p] > 0 and o[w] > 0) else np.nan
                          for w, p in zip(d.week, prev)]
        parts.append(d)
    m = pd.concat(parts, ignore_index=True)
    m["activity_status"] = np.select(
        [m.pre_activity, m.orders == 0, m.sudden_drop],
        ["pre_activity", "possible_interruption_unknown_cause", "low_activity"], default="active")
    m["week_start"] = m.week.map(lambda w: week_start(int(w), cfg).date())
    m["lower_bound_units"] = (m.k_missing_item_orders >= 1) & ~m.pre_activity
    return m


# --------------------------------------------------------------------------- alerts + evidence
def build_alerts(m: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    ramp_end = cfg["calendar"]["ramp_up_weeks"][1]
    cov_thr = cfg["evaluation"]["coverage_subset_threshold"]
    rows = []
    sel = m[~m.pre_activity & ((m.orders == 0) | m.all_zero_with_orders | m.sudden_drop)]
    for _, r in sel.iterrows():
        if r.orders == 0:
            cat = "A. no_orders"
            obs = f"0 orders in the week (run of {int(r.consec_no_order_weeks)} consecutive week(s) without orders)"
        elif r.all_zero_with_orders:
            cat = "B. orders_but_no_item_sales"
            obs = (f"{int(r.orders)} order(s) recorded but none has item rows "
                   f"(item coverage {r.item_coverage:.0%}); unit sales are unobservable")
        else:
            cat = "C. sudden_drop"
            obs = (f"{int(r.units_observed)} units vs trailing 8-week median {r.trailing_median_8:.1f} "
                   f"({r.units_observed / r.trailing_median_8:.0%}); robust z = {r.robust_z:.2f}")
        ev = []
        if r.is_holiday == 1:
            ev.append("holiday week in this store's region")
        if r.orders > 0 and r.item_coverage < cov_thr:
            ev.append(f"item coverage {r.item_coverage:.0%} < {cov_thr:.0%}: {int(r.k_missing_item_orders)} order(s) "
                      f"without item rows (ORDER_ITEM truncation) - units are a lower bound")
        if r.week <= ramp_end:
            ev.append("ramp-up period (weeks 1-45, customer acquisition; low order volume)")
        lower = bool(r.lower_bound_units) and r.orders > 0
        rows.append({
            "store_id": r.store_id, "week": int(r.week), "week_start": r.week_start, "split": r.split,
            "alert_category": cat, "alert_text": ALERT_TEXT, "observation": obs,
            "evidence_class": "Possible explanation" if ev else "Insufficient evidence - cause unknown",
            "possible_explanation": "; ".join(ev) if ev else "",
            "supporting_evidence": (f"orders={int(r.orders)}, orders_with_items={int(r.orders_with_items)}, "
                                    f"units={int(r.units_observed)}, holiday={int(r.is_holiday)}, "
                                    f"item_coverage={'n/a' if r.orders == 0 else f'{r.item_coverage:.3f}'}, "
                                    f"ramp_up={int(r.week <= ramp_end)}"),
            "units_lower_bound_flag": lower,
            "note": "Observed fact only. No store-opening or inventory data exist: closure or stock-out cannot be determined.",
        })
    a = pd.DataFrame(rows)
    for col in ("alert_text", "observation", "possible_explanation"):
        low = a[col].str.lower()
        assert not any(low.str.contains(w).any() for w in FORBIDDEN_WORDS), f"forbidden wording in {col}"
    return a.sort_values(["alert_category", "store_id", "week"]).reset_index(drop=True)


# --------------------------------------------------------------------------- permutation calibration (7.4)
def permutation_calibration(m: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    zs, zc = cfg["zero_sales_analysis"], cfg["zero_sales_analysis"]["store_drop"]
    copies, seed = zs["permutation_copies"], cfg["training"]["seeds"][0]
    rng = np.random.default_rng(seed)
    act = m[~m.pre_activity].sort_values(["store_id", "week"])
    stores = {s: (d.units_observed.to_numpy(), d.orders.to_numpy()) for s, d in act.groupby("store_id", sort=True)}
    evaluable = sum(max(len(u) - 8, 0) for u, _ in stores.values())
    observed = int(m.sudden_drop.sum())
    perm_counts = []
    for c in range(copies):
        total = 0
        for s, (u, o) in stores.items():
            idx = rng.permutation(len(u))
            total += int(sudden_drop_flags(u[idx], o[idx], zc["ratio_to_median8"], zc["robust_z"])[0].sum())
        perm_counts.append(total)
    perm = np.array(perm_counts)
    p_emp = (1 + int((perm >= observed).sum())) / (copies + 1)
    summary = {
        "flag": "store sudden_drop", "seed": seed, "copies": copies, "stores": len(stores),
        "evaluable_store_weeks": evaluable, "observed_flags": observed,
        "observed_rate_pct": round(100 * observed / evaluable, 4),
        "null_mean_flags": round(float(perm.mean()), 2), "null_min_flags": int(perm.min()), "null_max_flags": int(perm.max()),
        "null_mean_rate_pct": round(100 * perm.mean() / evaluable, 4),
        "observed_to_null_ratio": round(observed / perm.mean(), 3) if perm.mean() > 0 else np.nan,
        "empirical_p_one_sided": round(p_emp, 4),
        "distinguishable_from_chance": bool(observed > perm.max()),
        "decision": ("distinguishable from chance - usable in the root-cause table" if observed > perm.max() else
                     "NOT distinguishable from chance - reported, but not used in the root-cause table (methodology 7.4)"),
    }
    return pd.DataFrame({"copy": range(1, copies + 1), "null_flags": perm}), summary


def supplementary_post_ramp_calibration(m: pd.DataFrame, cfg: dict) -> dict:
    """SUPPLEMENTARY (interpretation only; the frozen decision above is unchanged): the same flag and the same
    permutation, restricted to post-ramp weeks (46-156), to show how much the ramp-up trend inflates the null."""
    zs, zc = cfg["zero_sales_analysis"], cfg["zero_sales_analysis"]["store_drop"]
    lo = cfg["calendar"]["ramp_up_weeks"][1] + 1
    rng = np.random.default_rng(cfg["training"]["seeds"][0])
    post = m[(~m.pre_activity) & (m.week >= lo)].sort_values(["store_id", "week"])
    stores = {s: (d.units_observed.to_numpy(), d.orders.to_numpy()) for s, d in post.groupby("store_id", sort=True)}
    obs = sum(int(sudden_drop_flags(u, o, zc["ratio_to_median8"], zc["robust_z"])[0].sum()) for u, o in stores.values())
    perm = []
    for _ in range(zs["permutation_copies"]):
        perm.append(sum(int(sudden_drop_flags(u[i], o[i], zc["ratio_to_median8"], zc["robust_z"])[0].sum())
                        for u, o in stores.values() for i in [rng.permutation(len(u))]))
    perm = np.array(perm)
    return {"scope": f"post-ramp weeks {lo}-156 only (supplementary, not the frozen decision)",
            "evaluable_store_weeks": sum(max(len(u) - 8, 0) for u, _ in stores.values()),
            "observed_flags": obs, "null_mean_flags": round(float(perm.mean()), 2),
            "null_min_flags": int(perm.min()), "null_max_flags": int(perm.max()),
            "empirical_p_one_sided": round((1 + int((perm >= obs).sum())) / (len(perm) + 1), 4),
            "observed_exceeds_all_null": bool(obs > perm.max())}


# --------------------------------------------------------------------------- per-store summary
def store_summary(m: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    act = m[~m.pre_activity]
    s = act.groupby("store_id").agg(first_active_week=("first_active_week", "first"), active_weeks=("week", "size"),
                                    weeks_no_orders=("orders", lambda x: int((x == 0).sum())),
                                    max_consec_no_order_weeks=("consec_no_order_weeks", "max"),
                                    weeks_orders_no_item_sales=("all_zero_with_orders", "sum"),
                                    sudden_drop_flags=("sudden_drop", "sum"),
                                    mean_units=("units_observed", "mean"),
                                    mean_zero_product_pct=("store_zero_product_pct", "mean"),
                                    mean_item_coverage=("item_coverage", "mean"))
    s["alerts_total"] = a.groupby("store_id").size().reindex(s.index, fill_value=0)
    s["alerts_insufficient_evidence"] = a[a.evidence_class.str.startswith("Insufficient")].groupby("store_id").size() \
        .reindex(s.index, fill_value=0)
    return s.round(3).reset_index()


def run(cfg: dict | None = None, verbose: bool = True) -> dict:
    cfg = cfg or load_config()
    out = ROOT / cfg["paths"]["outputs"] / "store_analysis"
    out.mkdir(parents=True, exist_ok=True)
    data = load_inputs(cfg)
    m = build_metrics(cfg, data)
    a = build_alerts(m, cfg)
    perm, cal = permutation_calibration(m, cfg)
    s = store_summary(m, a)
    cols = ["store_id", "week", "week_start", "split", "ramp_up", "valid_fold", "first_active_week", "pre_activity",
            "orders", "orders_with_items", "k_missing_item_orders", "item_coverage", "units_observed", "lower_bound_units",
            "n_products_with_sales", "n_products_probable_zero", "n_products_missing", "store_zero_product_pct",
            "store_share_of_chain_pct", "consec_no_order_weeks", "trailing_median_8", "robust_z", "sudden_drop",
            "yoy_ratio", "is_holiday", "all_zero_with_orders", "store_week_no_orders", "activity_status"]
    m = m[cols]
    m.to_parquet(out / "store_week_metrics.parquet", index=False)
    m.to_csv(out / "store_week_metrics.csv", index=False)
    a.to_csv(out / "store_alerts.csv", index=False)
    perm.to_csv(out / "permutation_null_counts.csv", index=False)
    pd.DataFrame([cal]).to_csv(out / "permutation_calibration_summary.csv", index=False)
    sup = supplementary_post_ramp_calibration(m, cfg)
    pd.DataFrame([sup]).to_csv(out / "permutation_calibration_post_ramp_supplementary.csv", index=False)
    s.to_csv(out / "store_summary.csv", index=False)
    counts = (a.groupby(["alert_category", "evidence_class"]).size().unstack(fill_value=0))
    counts["total"] = counts.sum(axis=1)
    counts.to_csv(out / "alert_counts.csv")
    if verbose:
        print("Store-week metrics:", m.shape, "| status:", m.activity_status.value_counts().to_dict())
        print("\nAlerts by category and evidence class:\n", counts.to_string())
        print("\nPermutation calibration:", {k: cal[k] for k in ("observed_flags", "null_mean_flags", "null_min_flags",
                                                                   "null_max_flags", "empirical_p_one_sided", "decision")})
        print("Supplementary post-ramp calibration:", sup)
    return {"metrics": m, "alerts": a, "perm": perm, "calibration": cal, "supplementary": sup, "summary": s, "counts": counts}


if __name__ == "__main__":
    run()
