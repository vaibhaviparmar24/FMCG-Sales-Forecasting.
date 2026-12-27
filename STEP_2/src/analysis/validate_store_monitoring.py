"""Phase 7 - independent validation of the store monitoring outputs + charts.

Every check recomputes a quantity by a DIFFERENT code path from Phase 5/6 outputs:
  S1  units per store-week = sum of store x product y_obs (and chain total 1,404,852)
  S2  orders / orders_with_items per store-week = recount from data/interim/orders.parquet
  S3  activity-status counts reconcile (sum = 21,840 store-weeks); category A/B/C counts
  S4  store_zero_product_pct for 20 random store-weeks recomputed by direct filtering
  S5  sudden_drop recomputed with a vectorised pandas implementation for all 140 stores (identical flags)
  S6  consec_no_order_weeks recomputed with a cumulative-sum method
  S7  store_share_of_chain sums to 100% in every week
  S8  no alert text mentions closure / stock-out; evidence class consistent with evidence
  S9  alerts = exactly the A/B/C weeks, no week in two categories; lower-bound marks match k >= 1
  S10 permutation calibration is reproducible with the same seed
Writes outputs/store_analysis/validation_checks.csv and the charts (*.png).
Run from the project root (after store_monitoring):   python -m src.analysis.validate_store_monitoring
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis import store_monitoring as sm
from src.utils.config import ROOT, load_config


def run(cfg: dict | None = None, verbose: bool = True) -> pd.DataFrame:
    cfg = cfg or load_config()
    out = ROOT / cfg["paths"]["outputs"] / "store_analysis"
    P, I = ROOT / cfg["paths"]["processed"], ROOT / cfg["paths"]["interim"]
    m = pd.read_parquet(out / "store_week_metrics.parquet")
    a = pd.read_csv(out / "store_alerts.csv")
    cal = pd.read_csv(out / "permutation_calibration_summary.csv").iloc[0]
    res = []

    def add(name, ok, detail=""):
        res.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)})
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    # S1
    sp = pd.read_parquet(P / "panel_store_product.parquet", columns=["store_id", "week", "y_obs", "zclass"])
    sp["store_id"] = sp.store_id.astype(str)
    u = sp.groupby(["store_id", "week"]).y_obs.sum()
    mm = m[~m.pre_activity].set_index(["store_id", "week"])
    add("S1 units per store-week = sum of store x product units", (u.reindex(mm.index).to_numpy() == mm.units_observed.to_numpy()).all()
        and int(m.units_observed.sum()) == 1_404_852, f"total {int(m.units_observed.sum()):,}")
    # S2
    o = pd.read_parquet(I / "orders.parquet", columns=["store_id", "week", "has_items"])
    oc = o.groupby(["store_id", "week"]).agg(n=("has_items", "size"), wi=("has_items", "sum"))
    j = m.set_index(["store_id", "week"]).join(oc).fillna({"n": 0, "wi": 0})
    add("S2 orders and orders_with_items = recount from orders.parquet",
        (j.n == j.orders).all() and (j.wi == j.orders_with_items).all(), f"{int(j.n.sum()):,} orders")
    # S3
    st = m.activity_status.value_counts()
    nA = int(((~m.pre_activity) & (m.orders == 0)).sum())
    nB = int(((~m.pre_activity) & (m.orders > 0) & (m.orders_with_items == 0)).sum())
    nC = int(m.sudden_drop.sum())
    add("S3 status counts sum to 21,840; categories A/B/C recomputed",
        st.sum() == 21_840 and nA == st.get("possible_interruption_unknown_cause", 0) and
        (a.alert_category.str.startswith("A").sum(), a.alert_category.str.startswith("B").sum(),
         a.alert_category.str.startswith("C").sum()) == (nA, nB, nC),
        f"A={nA}, B={nB}, C={nC}; status={st.to_dict()}")
    # S4
    rng = np.random.default_rng(3)
    smp = m[(~m.pre_activity) & (m.orders > 0)].sample(20, random_state=3)
    ok = True
    for _, r in smp.iterrows():
        z = sp[(sp.store_id == r.store_id) & (sp.week == r.week)].zclass
        known = z.isin([0, 1, 2]).sum()
        ok &= abs(100 * (z == 2).sum() / known - r.store_zero_product_pct) < 1e-9
    add("S4 store_zero_product_pct matches direct recomputation (20 random store-weeks)", ok)
    # S5 vectorised sudden drop
    zc = cfg["zero_sales_analysis"]["store_drop"]
    act = m[~m.pre_activity].sort_values(["store_id", "week"]).copy()
    g = act.groupby("store_id").units_observed
    med = g.transform(lambda x: x.shift(1).rolling(8, min_periods=8).median())
    mad = g.transform(lambda x: x.shift(1).rolling(8, min_periods=8).apply(lambda w: np.median(np.abs(w - np.median(w))), raw=True))
    z = (act.units_observed - med) / (1.4826 * mad)
    flag = (act.orders > 0) & (act.units_observed < zc["ratio_to_median8"] * med) & (mad > 0) & (z < zc["robust_z"])
    add("S5 sudden_drop recomputed with an independent vectorised method (all 140 stores)",
        (flag.to_numpy() == act.sudden_drop.to_numpy()).all(), f"{int(flag.sum())} flags")
    # S6 consecutive no-order weeks
    zero = (act.orders == 0).astype(int)
    grp = (zero == 0).groupby(act.store_id).cumsum()
    cno = zero.groupby([act.store_id, grp]).cumsum()
    add("S6 consec_no_order_weeks recomputed (cumulative-sum method)", (cno.to_numpy() == act.consec_no_order_weeks.to_numpy()).all(),
        f"max run {int(cno.max())} weeks")
    # S7
    sh = m[~m.pre_activity].groupby("week").store_share_of_chain_pct.sum()
    add("S7 store shares sum to 100% in every week", np.allclose(sh, 100), f"{len(sh)} weeks")
    # S8 wording + evidence consistency
    text = (a.alert_text + " " + a.observation + " " + a.possible_explanation.fillna("")).str.lower()
    bad = [w for w in sm.FORBIDDEN_WORDS if text.str.contains(w).any()]
    cons = ((a.evidence_class == "Possible explanation") == a.possible_explanation.fillna("").ne("")).all()
    add("S8 no alert claims closure or stock-out; evidence class consistent with evidence", not bad and cons,
        f"forbidden words found: {bad}")
    # S9
    keyset = set(map(tuple, a[["store_id", "week"]].to_numpy()))
    want = set(map(tuple, m.loc[(~m.pre_activity) & ((m.orders == 0) | m.all_zero_with_orders | m.sudden_drop), ["store_id", "week"]].to_numpy()))
    lb = a.merge(m[["store_id", "week", "k_missing_item_orders", "orders"]], on=["store_id", "week"])
    add("S9 alerts are exactly the A/B/C weeks; no duplicates; lower-bound marks = (k >= 1 and orders > 0)",
        keyset == want and len(a) == len(keyset) and
        (lb.units_lower_bound_flag == ((lb.k_missing_item_orders >= 1) & (lb.orders > 0))).all(), f"{len(a)} alerts")
    # S10 reproducibility
    _, cal2 = sm.permutation_calibration(m, cfg)
    add("S10 permutation calibration reproducible with the same seed",
        cal2["null_mean_flags"] == cal.null_mean_flags and cal2["null_max_flags"] == cal.null_max_flags,
        f"null mean {cal2['null_mean_flags']}, max {cal2['null_max_flags']}")
    df = pd.DataFrame(res)
    df.to_csv(out / "validation_checks.csv", index=False)
    if verbose:
        print(f"\nPhase 7 validation: {(df.status == 'PASS').sum()} passed, {(df.status == 'FAIL').sum()} failed")
    charts(m, a, cfg)
    return df


def charts(m: pd.DataFrame, a: pd.DataFrame, cfg: dict) -> None:
    out = ROOT / cfg["paths"]["outputs"] / "store_analysis"
    # 1. status heat map store x week
    codes = {"pre_activity": 0, "active": 1, "low_activity": 2, "possible_interruption_unknown_cause": 3}
    grid = m.assign(c=m.activity_status.map(codes)).pivot(index="store_id", columns="week", values="c")
    grid = grid.copy(); grid[m.pivot(index="store_id", columns="week", values="all_zero_with_orders").fillna(False).astype(bool)] = 4
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#d9d9d9", "#f7fbff", "#fd8d3c", "#a50f15", "#6a51a3"])
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(grid.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=4, interpolation="nearest",
              extent=[0.5, 156.5, len(grid) + 0.5, 0.5])
    ax.axvline(125.5, color="k", lw=1); ax.axvline(45.5, color="k", ls=":", lw=1)
    ax.set_xlabel("project week (test starts after the solid line; ramp-up ends at the dotted line)"); ax.set_ylabel("store (140)")
    ax.set_yticks([])
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(cmap.colors, ["pre-activity", "active", "sudden-drop flag",
              "no orders (A)", "orders, no item sales (B)"])], loc="upper center", bbox_to_anchor=(.5, -.12), ncol=5, fontsize=8)
    ax.set_title("Store activity status by week (140 stores x 156 weeks)")
    fig.tight_layout(); fig.savefig(out / "store_status_heatmap.png", dpi=130); plt.close(fig)
    # 2. alerts per week with chain orders
    chain = m[~m.pre_activity].groupby("week").orders.sum()
    per = a.groupby(["week", "alert_category"]).size().unstack(fill_value=0).reindex(range(1, 157), fill_value=0)
    fig, ax1 = plt.subplots(figsize=(11, 4))
    bottom = np.zeros(len(per))
    for col, c in zip(per.columns, ["#a50f15", "#6a51a3", "#fd8d3c"]):
        ax1.bar(per.index, per[col], bottom=bottom, color=c, label=col, width=.9); bottom += per[col].to_numpy()
    ax1.set_ylabel("alerts (store-weeks)"); ax1.set_xlabel("project week")
    ax2 = ax1.twinx(); ax2.plot(chain.index, chain.values, color="grey", lw=1, label="chain orders"); ax2.set_ylabel("chain orders")
    ax1.axvline(125.5, color="k", lw=1); ax1.legend(loc="upper left", fontsize=8); ax1.set_title("Store alerts per week and chain order volume")
    fig.tight_layout(); fig.savefig(out / "alerts_per_week.png", dpi=130); plt.close(fig)
    # 3. permutation calibration
    perm = pd.read_csv(out / "permutation_null_counts.csv")
    cal = pd.read_csv(out / "permutation_calibration_summary.csv").iloc[0]
    sup = pd.read_csv(out / "permutation_calibration_post_ramp_supplementary.csv").iloc[0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].hist(perm.null_flags, bins=10, color="#9ecae1", label="20 permuted copies (null)")
    ax[0].axvline(cal.observed_flags, color="#a50f15", lw=2, label=f"observed = {int(cal.observed_flags)}")
    ax[0].set_title("Frozen calibration (all active weeks)"); ax[0].set_xlabel("sudden-drop flags"); ax[0].legend(fontsize=8)
    ax[1].bar(["observed", "null mean", "null max"], [sup.observed_flags, sup.null_mean_flags, sup.null_max_flags],
              color=["#a50f15", "#9ecae1", "#6baed6"])
    ax[1].set_title("Supplementary: post-ramp weeks only"); ax[1].set_ylabel("flags")
    fig.tight_layout(); fig.savefig(out / "permutation_calibration.png", dpi=130); plt.close(fig)
    # 4. example store with the most flags
    s = a[a.alert_category.str.startswith("C")].store_id.value_counts().index[0]
    d = m[(m.store_id == s) & ~m.pre_activity]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(d.week, d.units_observed, lw=1, label="weekly units (observed)")
    ax.plot(d.week, d.trailing_median_8, lw=1, ls="--", label="trailing 8-week median")
    f = d[d.sudden_drop]
    ax.scatter(f.week, f.units_observed, color="#a50f15", zorder=3, label="sudden-drop flag")
    ax.axvline(125.5, color="k", lw=1); ax.legend(fontsize=8); ax.set_xlabel("project week"); ax.set_ylabel("units")
    ax.set_title(f"Example: {s} (store with the most sudden-drop flags)")
    fig.tight_layout(); fig.savefig(out / "example_store_flags.png", dpi=130); plt.close(fig)
    # 5. zero-product share over time
    q = m[(~m.pre_activity) & (m.orders > 0)].groupby("week").store_zero_product_pct.quantile([.1, .5, .9]).unstack()
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.fill_between(q.index, q[0.1], q[0.9], alpha=.3, label="10th-90th percentile of stores")
    ax.plot(q.index, q[0.5], label="median store"); ax.axvline(125.5, color="k", lw=1)
    ax.set_ylabel("% of products with 0 units"); ax.set_xlabel("project week"); ax.legend(fontsize=8)
    ax.set_title("Share of the 200 products with zero sales per store-week (probable zeros; missing cells excluded)")
    fig.tight_layout(); fig.savefig(out / "zero_product_share.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    run()
