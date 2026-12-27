"""Phase 5 - Step 3: validate the panels and produce counts, sensitivity and coverage outputs.

Validation checks required by the frozen methodology (3.5), each recomputed INDEPENDENTLY
from the raw CSVs or with separate code (not by re-reading the classifier's own logic):
  1. cell counts reconcile with the full grids and the classes sum to the grid
  2. no pre-activity week has a row/value
  3. unit totals reconcile with a raw ORDER_ITEM x ORDER join
  4. every possible_interruption week has 0 orders and k = 0
  5. every uncertain / probable zero satisfies its rule (q^U via scipy, recomputed)
  6. 20 random cells spot-checked against the raw CSV files
Plus: split checks, class counts, sensitivity tables (thresholds 0.70/0.80/0.90; q^U vs q_hat;
full-training q vs last-26-training-weeks q), q drift 2024 vs 2025 training weeks,
coverage tables and charts. Outputs go to outputs/preprocessing/.

Run from the project root (after build_panels):   python -m src.data.validate_panels
"""
from __future__ import annotations

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta

from src.data.build_panels import CLASSES, MISSING_CLASSES, estimate_q
from src.utils.config import ROOT, load_config


def _raw(name, cfg, **kw):
    return pd.read_csv(ROOT / cfg["paths"]["raw"] / f"{name}.csv", **kw)


def run_checks(cfg: dict, verbose: bool = True) -> pd.DataFrame:
    proc, out = ROOT / cfg["paths"]["processed"], ROOT / cfg["paths"]["outputs"] / "preprocessing"
    out.mkdir(parents=True, exist_ok=True)
    sc = pd.read_parquet(proc / "panel_store_category.parquet")
    sp = pd.read_parquet(proc / "panel_store_product.parquet")
    sw = pd.read_parquet(proc / "store_week.parquet")
    pw = pd.read_parquet(proc / "panel_product.parquet")
    res = []

    def add(name, ok, detail=""):
        res.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)})
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    W, n_store = cfg["calendar"]["n_weeks"], sw.store_id.nunique()
    pre_sw = int(sw.pre_activity.sum())
    # 1. grid reconciliation
    add("1a store-week grid = 140 x 156", len(sw) == n_store * W, f"{len(sw):,}")
    add("1b store x category rows = 218,400 grid - 10 x pre-activity store-weeks",
        len(sc) == 218_400 - 10 * pre_sw, f"{len(sc):,} = 218,400 - 10 x {pre_sw}")
    add("1c store x product rows = 4,368,000 grid - 200 x pre-activity store-weeks",
        len(sp) == 4_368_000 - 200 * pre_sw, f"{len(sp):,} = 4,368,000 - 200 x {pre_sw}")
    add("1d every row has exactly one class (classes sum to rows)",
        sc.zclass.isin(CLASSES).all() and sp.zclass.isin(CLASSES).all())
    add("1e product x week = 200 x 156", len(pw) == 200 * W, f"{len(pw):,}")

    # 2. no pre-activity rows
    first = sw.groupby("store_id").first_active_week.first()
    add("2  no panel row before the store's first recorded order",
        (sc.week >= sc.store_id.map(first).astype(int)).all() and (sp.week >= sp.store_id.map(first).astype(int)).all())

    # 3. unit totals vs an independent raw join
    oi = _raw("ORDER_ITEM", cfg, usecols=["order_id", "product_id", "quantity"])
    o = _raw("ORDER", cfg, usecols=["order_id", "store_id", "order_date"])
    raw_units = int(oi.merge(o, on="order_id").quantity.sum())
    add("3  units: panels = raw ORDER_ITEM x ORDER join",
        raw_units == int(sc.y_obs.sum()) == int(sp.y_obs.sum()) == int(sw.units_observed.sum()) == int(pw.y_obs.sum()),
        f"{raw_units:,} units")
    add("3b order lines joined = 1,048,575", len(oi.merge(o, on="order_id")) == 1_048_575)

    # 4. interruption weeks
    intr = sc[sc.zclass == 5].merge(sw, on=["store_id", "week"], suffixes=("", "_sw"))
    add("4  every possible_interruption week has 0 orders and k = 0",
        (intr.orders == 0).all() and (intr.k_missing_item_orders == 0).all(), f"{intr[['store_id','week']].drop_duplicates().shape[0]} store-weeks")

    # 5. independent recomputation of the zero rule
    zr = cfg["zero_rules"]
    for name, df, key in (("store x category", sc, "category_id"), ("store x product", sp, "product_id")):
        # independent: count n and N directly from raw files with plain pandas
        o2 = o.copy(); o2["d"] = pd.to_datetime(o2.order_date, format="%d-%m-%Y")
        o2["w"] = (o2.d - pd.Timestamp(cfg["calendar"]["first_week_start"])).dt.days // 7 + 1
        lines = oi.merge(o2[["order_id", "store_id", "w"]], on="order_id")
        if key == "category_id":
            lines = lines.merge(_raw("PRODUCT", cfg, usecols=["product_id", "category_id"]), on="product_id")
        trn = lines[lines.w <= cfg["calendar"]["train_weeks"][1]]
        N = trn.groupby("store_id").order_id.nunique()
        n = trn.groupby(["store_id", key]).order_id.nunique()
        zeros = df[(df.y_obs == 0) & (df.zclass != 5)][["store_id", key, "k_missing_item_orders", "zclass"]].copy()
        zeros["n"] = n.reindex(pd.MultiIndex.from_frame(zeros[["store_id", key]].astype(str))).fillna(0).to_numpy()
        zeros["N"] = N.reindex(zeros.store_id.astype(str)).to_numpy()
        qU = beta.ppf(zr["q_upper_quantile"], zeros.n + 0.5, zeros.N - zeros.n + 0.5)
        P = (1 - qU) ** zeros.k_missing_item_orders
        expect = np.where(zeros.N < zr["min_store_support_orders"], 4,
                          np.where((zeros.k_missing_item_orders == 0) | (P >= zr["p_absent_threshold"]), 2, 3))
        add(f"5  {name}: every zero class matches an independent recomputation",
            (expect == zeros.zclass.to_numpy()).all(), f"{len(zeros):,} zero cells, mismatches {(expect != zeros.zclass.to_numpy()).sum()}")

    # 6. spot check against raw files
    rng = np.random.default_rng(2025)
    picks = sp.iloc[rng.choice(len(sp), 20, replace=False)][["store_id", "product_id", "week", "y_obs"]]
    o2 = o.copy(); o2["d"] = pd.to_datetime(o2.order_date, format="%d-%m-%Y")
    rows, ok_all = [], True
    for _, r in picks.iterrows():
        start = pd.Timestamp(cfg["calendar"]["first_week_start"]) + pd.Timedelta(weeks=int(r.week) - 1)
        ids = o2[(o2.store_id == r.store_id) & (o2.d >= start) & (o2.d < start + pd.Timedelta(days=7))].order_id
        raw_u = int(oi[oi.order_id.isin(ids) & (oi.product_id == r.product_id)].quantity.sum())
        rows.append({"store_id": r.store_id, "product_id": r.product_id, "week": int(r.week),
                     "week_start": start.date(), "panel_units": int(r.y_obs), "raw_units": raw_u, "match": raw_u == r.y_obs})
        ok_all &= raw_u == r.y_obs
    pd.DataFrame(rows).to_csv(out / "spot_check_20_cells.csv", index=False)
    add("6  20 random store x product cells match the raw CSVs", ok_all, "see spot_check_20_cells.csv")

    # split checks
    for name, df in (("store x category", sc), ("store x product", sp), ("product", pw)):
        okk = ((df.split == "train") == (df.week <= 125)).all() and ((df.split == "test") == (df.week >= 126)).all()
        add(f"split {name}: train = weeks 1-125, test = weeks 126-156", okk)
    add("missing targets are NaN, never 0", sc.loc[sc.zclass.isin(MISSING_CLASSES), "y"].isna().all()
        and sp.loc[sp.zclass.isin(MISSING_CLASSES), "y"].isna().all() and pw.loc[pw.zclass.isin(MISSING_CLASSES), "y"].isna().all())
    df = pd.DataFrame(res)
    df.to_csv(out / "panel_validation_checks.csv", index=False)
    if verbose:
        print(f"\nPanel validation: {(df.status == 'PASS').sum()} passed, {(df.status == 'FAIL').sum()} failed")
    return df


def class_counts(cfg: dict) -> pd.DataFrame:
    proc, out = ROOT / cfg["paths"]["processed"], ROOT / cfg["paths"]["outputs"] / "preprocessing"
    rows = []
    for level, f in (("store x category (primary)", "panel_store_category"), ("store x product (analysis)", "panel_store_product"),
                     ("product x week (secondary)", "panel_product")):
        df = pd.read_parquet(proc / f"{f}.parquet", columns=["zclass", "split"])
        t = df.groupby(["zclass", "split"]).size().unstack(fill_value=0).reindex(columns=["train", "test"], fill_value=0)
        for z, r in t.iterrows():
            rows.append({"level": level, "class": CLASSES[z], "train": int(r.train), "test": int(r.test),
                         "total": int(r.sum()), "pct_of_rows": round(100 * r.sum() / len(df), 3)})
    cc = pd.DataFrame(rows)
    cc.to_csv(out / "class_counts.csv", index=False)
    return cc


def sensitivity(cfg: dict) -> pd.DataFrame:
    """Class counts of zero cells under thresholds x q-variants (only the frozen variant is used for modelling)."""
    proc, interim = ROOT / cfg["paths"]["processed"], ROOT / cfg["paths"]["interim"]
    out = ROOT / cfg["paths"]["outputs"] / "preprocessing"
    o, lines = pd.read_parquet(interim / "orders.parquet"), pd.read_parquet(interim / "order_lines.parquet")
    zr, tr = cfg["zero_rules"], cfg["calendar"]["train_weeks"]
    rows, drift_rows = [], []
    for level, f, key in (("store x category", "panel_store_category", "category_id"),
                          ("store x product", "panel_store_product", "product_id")):
        df = pd.read_parquet(proc / f"{f}.parquet", columns=["store_id", key, "week", "y_obs", "zclass", "k_missing_item_orders", "split"])
        z = df[(df.y_obs == 0) & (df.zclass != 5)].copy()
        z["store_id"], z[key] = z.store_id.astype(str), z[key].astype(str)
        stores, items = sorted(o.store_id.unique()), sorted(lines[key].unique())
        q_full = estimate_q(o, lines, key, stores, items, cfg, (tr[0], tr[1]))
        q_last = estimate_q(o, lines, key, stores, items, cfg, (tr[1] - 25, tr[1]))
        variants = {"q_upper, full training (FROZEN)": q_full.set_index(["store_id", key]).q_upper,
                    "q_hat, full training": q_full.set_index(["store_id", key]).q_hat,
                    "q_upper, last 26 training weeks": q_last.set_index(["store_id", key]).q_upper}
        idx = pd.MultiIndex.from_frame(z[["store_id", key]])
        for vname, q in variants.items():
            qv = q.reindex(idx).to_numpy()
            P = (1 - qv) ** z.k_missing_item_orders.to_numpy()
            for th in zr["sensitivity_thresholds"]:
                probable = (z.k_missing_item_orders.to_numpy() == 0) | (P >= th)
                for sp_name in ("train", "test", "all"):
                    m = np.ones(len(z), bool) if sp_name == "all" else (z.split == sp_name).to_numpy()
                    rows.append({"level": level, "q_variant": vname, "threshold": th, "split": sp_name,
                                 "zero_cells": int(m.sum()), "probable_zero": int((probable & m).sum()),
                                 "uncertain_zero_missing_items": int((~probable & m).sum()),
                                 "uncertain_pct": round(100 * (~probable & m).sum() / max(m.sum(), 1), 2),
                                 "frozen_setting": vname.endswith("(FROZEN)") and th == zr["p_absent_threshold"]})
        # q drift: 2024 training weeks (46-97) vs 2025 training weeks (98-125)
        q24 = estimate_q(o, lines, key, stores, items, cfg, (46, 97)).set_index(["store_id", key]).q_hat
        q25 = estimate_q(o, lines, key, stores, items, cfg, (98, tr[1])).set_index(["store_id", key]).q_hat
        d = (q25 - q24).abs()
        drift_rows.append({"level": level, "pairs": len(d), "mean_abs_drift": round(float(d.mean()), 5),
                           "median_abs_drift": round(float(d.median()), 5), "p95_abs_drift": round(float(d.quantile(.95)), 5),
                           "max_abs_drift": round(float(d.max()), 5), "mean_q_2024": round(float(q24.mean()), 5),
                           "mean_q_2025": round(float(q25.mean()), 5)})
    s = pd.DataFrame(rows)
    s.to_csv(out / "sensitivity_zero_classification.csv", index=False)
    pd.DataFrame(drift_rows).to_csv(out / "q_drift_2024_vs_2025.csv", index=False)
    return s


def coverage(cfg: dict) -> dict:
    proc, interim = ROOT / cfg["paths"]["processed"], ROOT / cfg["paths"]["interim"]
    out = ROOT / cfg["paths"]["outputs"] / "preprocessing"
    sw = pd.read_parquet(proc / "store_week.parquet")
    o = pd.read_parquet(interim / "orders.parquet")
    miss = pd.read_csv(interim / "orders_missing_items.csv")
    act = sw[~sw.pre_activity & (sw.orders > 0)]
    act = act.assign(year=(pd.Timestamp(cfg["calendar"]["first_week_start"]) + pd.to_timedelta((act.week - 1) * 7, "D")).dt.year)
    by = []
    for name, g in [("train", act[act.split == "train"]), ("test", act[act.split == "test"]),
                    ("test weeks in 2025", act[(act.split == "test") & (act.year == 2025)]),
                    ("test weeks in 2026", act[(act.split == "test") & (act.year == 2026)]), ("all", act)]:
        by.append({"period": name, "store_weeks": len(g), "orders": int(g.orders.sum()),
                   "orders_missing_items": int(g.k_missing_item_orders.sum()),
                   "order_coverage": round(float(g.orders_with_items.sum() / g.orders.sum()), 4),
                   "mean_store_week_coverage": round(float(g.item_coverage.mean()), 4),
                   "share_store_weeks_k_ge_1": round(float((g.k_missing_item_orders >= 1).mean()), 4),
                   "share_store_weeks_coverage_ge_0.9": round(float((g.item_coverage >= 0.9).mean()), 4)})
    cov = pd.DataFrame(by)
    cov.to_csv(out / "coverage_summary.csv", index=False)
    ch = o.groupby(["split", "channel_id"]).has_items.mean().unstack().round(4)
    ch.to_csv(out / "coverage_by_split_channel.csv")
    wk = sw[~sw.pre_activity].groupby("week").agg(orders=("orders", "sum"), with_items=("orders_with_items", "sum"))
    wk["coverage"] = wk.with_items / wk.orders
    wk.to_csv(out / "coverage_by_week.csv")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(wk.index, 100 * wk.coverage, lw=1.2)
    ax.axvspan(125.5, 156.5, color="grey", alpha=.15, label="test period (weeks 126-156)")
    ax.axvline(45.5, ls=":", color="k", lw=1, label="end of ramp-up (week 45)")
    ax.set_xlabel("project week"); ax.set_ylabel("% orders with item rows")
    ax.set_title("ORDER_ITEM coverage by week (orders with items / all orders)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "coverage_by_week.png", dpi=130); plt.close(fig)
    summary = {"orders_total": len(o), "orders_missing_items": len(miss),
               "orders_missing_items_pct": round(100 * len(miss) / len(o), 2),
               "orders_missing_items_train": int((miss.split == "train").sum()),
               "orders_missing_items_test": int((miss.split == "test").sum())}
    (out / "truncation_summary.json").write_text(json.dumps(summary, indent=2))
    return {"coverage": cov, "by_channel": ch, "summary": summary}


def class_chart(cc: pd.DataFrame, cfg: dict) -> None:
    out = ROOT / cfg["paths"]["outputs"] / "preprocessing"
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, level in zip(axes, ["store x category (primary)", "store x product (analysis)"]):
        d = cc[cc.level == level].set_index("class")[["train", "test"]]
        d.plot.barh(ax=ax, logx=True)
        ax.set_title(level); ax.set_xlabel("cells (log scale)"); ax.grid(alpha=.3, axis="x")
    fig.tight_layout(); fig.savefig(out / "class_counts.png", dpi=130); plt.close(fig)


def main():
    cfg = load_config()
    checks = run_checks(cfg)
    cc = class_counts(cfg); class_chart(cc, cfg)
    s = sensitivity(cfg)
    cov = coverage(cfg)
    print("\nClass counts:\n", cc.to_string(index=False))
    print("\nSensitivity (all weeks):\n", s[s.split == "all"].to_string(index=False))
    print("\nCoverage:\n", cov["coverage"].to_string(index=False))
    print("\nTruncation:", cov["summary"])
    print("\nq drift:\n", pd.read_csv(ROOT / "outputs/preprocessing/q_drift_2024_vs_2025.csv").to_string(index=False))
    return checks


if __name__ == "__main__":
    main()
