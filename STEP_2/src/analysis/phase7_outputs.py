"""Phase 7 - output completion (packaging only).

Reads ONLY the existing Phase 7 outputs in outputs/store_analysis/ and re-expresses them as the requested
summary tables, charts, validation report and findings text. NOTHING is recomputed: no threshold, flag,
alert, permutation result or conclusion is changed. Every derived total is cross-checked against the
source files at the end (consistency checks), and every file is verified to exist and contain data.

Run from the project root:   python -m src.analysis.phase7_outputs
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.config import ROOT, load_config

SRC_NOTE = "derived from existing Phase 7 outputs; no recalculation"


def load(out):
    return {
        "m": pd.read_parquet(out / "store_week_metrics.parquet"),
        "a": pd.read_csv(out / "store_alerts.csv"),
        "cal": pd.read_csv(out / "permutation_calibration_summary.csv").iloc[0],
        "sup": pd.read_csv(out / "permutation_calibration_post_ramp_supplementary.csv").iloc[0],
        "null": pd.read_csv(out / "permutation_null_counts.csv"),
        "val": pd.read_csv(out / "validation_checks.csv"),
        "counts": pd.read_csv(out / "alert_counts.csv"),
    }


def no_order_runs(m: pd.DataFrame) -> pd.DataFrame:
    """Episodes of consecutive no-order weeks, read from the existing consec_no_order_weeks column:
    an episode ends at a week whose run length is > 0 and the next week's run length is 0 (or series end)."""
    d = m[~m.pre_activity].sort_values(["store_id", "week"])
    nxt = d.groupby("store_id").consec_no_order_weeks.shift(-1).fillna(0)
    end = d[(d.consec_no_order_weeks > 0) & (nxt == 0)]
    return pd.DataFrame({"store_id": end.store_id.to_numpy(), "start_week": (end.week - end.consec_no_order_weeks + 1).to_numpy(),
                         "end_week": end.week.to_numpy(), "duration_weeks": end.consec_no_order_weeks.astype(int).to_numpy()})


def build(cfg: dict | None = None, verbose: bool = True) -> dict:
    cfg = cfg or load_config()
    out = ROOT / cfg["paths"]["outputs"] / "store_analysis"
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    D = load(out)
    m, a, cal, sup = D["m"], D["a"], D["cal"], D["sup"]
    act = m[~m.pre_activity]
    cat = a.alert_category.str[0]

    # ---------------------------------------------------------------- 1. weekly monitoring summary
    w = act.groupby("week").agg(week_start=("week_start", "first"), split=("split", "first"), ramp_up=("ramp_up", "first"),
                                active_stores=("store_id", "size"), stores_with_orders=("orders", lambda x: int((x > 0).sum())),
                                chain_orders=("orders", "sum"), chain_orders_with_items=("orders_with_items", "sum"),
                                chain_units_observed=("units_observed", "sum"),
                                median_store_zero_product_pct=("store_zero_product_pct", "median"),
                                holiday_stores=("is_holiday", "sum"))
    w["chain_item_coverage"] = (w.chain_orders_with_items / w.chain_orders).round(4)
    per = a.assign(c=cat).groupby(["week", "c"]).size().unstack(fill_value=0).reindex(w.index, fill_value=0)
    w["alerts_A_no_orders"] = per.get("A", 0)
    w["alerts_B_orders_no_item_sales"] = per.get("B", 0)
    w["alerts_C_sudden_drop"] = per.get("C", 0)
    w["alerts_total"] = w[["alerts_A_no_orders", "alerts_B_orders_no_item_sales", "alerts_C_sudden_drop"]].sum(axis=1)
    pre = m[m.pre_activity].groupby("week").size()
    w.insert(3, "pre_activity_stores", pre.reindex(w.index, fill_value=0).to_numpy())
    w = w.reset_index()
    w.to_csv(out / "weekly_monitoring_summary.csv", index=False)

    # ---------------------------------------------------------------- 2. zero-sales summary (by period)
    ho = act[act.orders > 0]
    periods = {"all active store-weeks with orders": ho, "train (weeks 1-125)": ho[ho.split == "train"],
               "test (weeks 126-156)": ho[ho.split == "test"], "ramp-up (weeks 1-45)": ho[ho.week <= 45],
               "post-ramp (weeks 46-156)": ho[ho.week > 45]}
    z = []
    for name, g in periods.items():
        z.append({"period": name, "store_weeks": len(g),
                  "product_cells_with_sales": int(g.n_products_with_sales.sum()),
                  "product_cells_probable_zero": int(g.n_products_probable_zero.sum()),
                  "product_cells_missing_not_zero": int(g.n_products_missing.sum()),
                  "mean_store_zero_product_pct": round(float(g.store_zero_product_pct.mean()), 3),
                  "median_store_zero_product_pct": round(float(g.store_zero_product_pct.median()), 3),
                  "p10_store_zero_product_pct": round(float(g.store_zero_product_pct.quantile(.1)), 3),
                  "p90_store_zero_product_pct": round(float(g.store_zero_product_pct.quantile(.9)), 3),
                  "store_weeks_all_products_zero_with_orders": int(g.all_zero_with_orders.sum()),
                  "note": "zero share = probable zeros / (products with sales + probable zeros); missing cells excluded; " + SRC_NOTE})
    zs = pd.DataFrame(z)
    zs.to_csv(out / "zero_sales_summary.csv", index=False)

    # ---------------------------------------------------------------- 3. sudden-drop summary
    c = a[cat == "C"]
    rows = [("flags_total", len(c), "store_alerts.csv"), ("stores_with_flags", c.store_id.nunique(), "store_alerts.csv"),
            ("stores_without_flags", 140 - c.store_id.nunique(), "store_alerts.csv"),
            ("max_flags_per_store", int(c.store_id.value_counts().max()), "store_alerts.csv"),
            ("flags_train", int((c.split == "train").sum()), "store_alerts.csv"),
            ("flags_test", int((c.split == "test").sum()), "store_alerts.csv"),
            ("flags_ramp_up_weeks_1_45", int((c.week <= 45).sum()), "store_alerts.csv"),
            ("flags_post_ramp_weeks_46_156", int((c.week > 45).sum()), "store_alerts.csv"),
            ("flags_possible_explanation", int((c.evidence_class == "Possible explanation").sum()), "store_alerts.csv"),
            ("flags_insufficient_evidence_cause_unknown", int(c.evidence_class.str.startswith("Insufficient").sum()), "store_alerts.csv"),
            ("evidence_mentions_holiday", int(c.possible_explanation.fillna("").str.contains("holiday").sum()), "store_alerts.csv"),
            ("evidence_mentions_item_coverage_below_90pct", int(c.possible_explanation.fillna("").str.contains("coverage").sum()), "store_alerts.csv"),
            ("evidence_mentions_ramp_up", int(c.possible_explanation.fillna("").str.contains("ramp-up").sum()), "store_alerts.csv"),
            ("flags_units_lower_bound_k_ge_1", int(c.units_lower_bound_flag.sum()), "store_alerts.csv"),
            ("first_flag_week", int(c.week.min()), "store_alerts.csv"), ("last_flag_week", int(c.week.max()), "store_alerts.csv"),
            ("calibration_evaluable_store_weeks", int(cal.evaluable_store_weeks), "permutation_calibration_summary.csv"),
            ("calibration_observed_flags", int(cal.observed_flags), "permutation_calibration_summary.csv"),
            ("calibration_observed_rate_pct", cal.observed_rate_pct, "permutation_calibration_summary.csv"),
            ("calibration_null_mean_flags", cal.null_mean_flags, "permutation_calibration_summary.csv"),
            ("calibration_null_min_flags", int(cal.null_min_flags), "permutation_calibration_summary.csv"),
            ("calibration_null_max_flags", int(cal.null_max_flags), "permutation_calibration_summary.csv"),
            ("calibration_null_mean_rate_pct", cal.null_mean_rate_pct, "permutation_calibration_summary.csv"),
            ("calibration_empirical_p_one_sided", cal.empirical_p_one_sided, "permutation_calibration_summary.csv"),
            ("calibration_decision", cal.decision, "permutation_calibration_summary.csv"),
            ("supplementary_post_ramp_observed_flags", int(sup.observed_flags), "permutation_calibration_post_ramp_supplementary.csv"),
            ("supplementary_post_ramp_null_mean_flags", sup.null_mean_flags, "permutation_calibration_post_ramp_supplementary.csv"),
            ("supplementary_post_ramp_null_range", f"{int(sup.null_min_flags)}-{int(sup.null_max_flags)}", "permutation_calibration_post_ramp_supplementary.csv"),
            ("supplementary_post_ramp_empirical_p", sup.empirical_p_one_sided, "permutation_calibration_post_ramp_supplementary.csv")]
    sd = pd.DataFrame(rows, columns=["metric", "value", "source_file"])
    sd.to_csv(out / "sudden_drop_summary.csv", index=False)

    # ---------------------------------------------------------------- 4. interruption summary (A and B)
    runs = no_order_runs(m)
    ab = a[cat.isin(["A", "B"])]
    b = a[cat == "B"].sort_values(["store_id", "week"])
    b_consec = int((b.groupby("store_id").week.diff() == 1).sum())
    irows = []
    for label, g in (("A. no_orders", a[cat == "A"]), ("B. orders_but_no_item_sales", b)):
        irows.append({"category": label, "store_weeks": len(g), "stores": g.store_id.nunique(),
                      "first_week": int(g.week.min()), "last_week": int(g.week.max()),
                      "first_week_start": g.week_start.min(), "last_week_start": g.week_start.max(),
                      "train_store_weeks": int((g.split == "train").sum()), "test_store_weeks": int((g.split == "test").sum()),
                      "in_ramp_up": int((g.week <= 45).sum()),
                      "possible_explanation": int((g.evidence_class == "Possible explanation").sum()),
                      "insufficient_evidence": int(g.evidence_class.str.startswith("Insufficient").sum()),
                      "holiday_weeks": int(g.possible_explanation.fillna("").str.contains("holiday").sum())})
    irows[0].update({"episodes": len(runs), "episodes_1_week": int((runs.duration_weeks == 1).sum()),
                     "episodes_2_weeks": int((runs.duration_weeks == 2).sum()), "episodes_3_weeks": int((runs.duration_weeks == 3).sum()),
                     "max_duration_weeks": int(runs.duration_weeks.max())})
    irows[1].update({"episodes": len(b) - b_consec, "episodes_1_week": len(b) - 2 * b_consec,
                     "episodes_2_weeks": b_consec, "episodes_3_weeks": 0,
                     "max_duration_weeks": 2 if b_consec else 1})
    it = pd.DataFrame(irows)
    it["note"] = "possible interruption; closure / stock-out cannot be determined (no opening or inventory data); " + SRC_NOTE
    it.to_csv(out / "interruption_summary.csv", index=False)
    runs.to_csv(out / "interruption_episodes.csv", index=False)

    # ---------------------------------------------------------------- figures
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(w.week, w.chain_units_observed, lw=1.4, label="units sold (item-observed orders)")
    ax2 = ax.twinx(); ax2.plot(w.week, w.chain_orders, lw=1, color="grey", alpha=.8, label="orders (all)")
    ax.axvspan(125.5, 156.5, color="grey", alpha=.12); ax.axvline(45.5, ls=":", color="k", lw=1)
    ax.set_xlabel("project week (grey = test period; dotted = end of ramp-up)"); ax.set_ylabel("units"); ax2.set_ylabel("orders")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")
    ax.set_title("Weekly total sales trend (chain, 140 stores)"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(fig_dir / "weekly_total_sales_trend.png", dpi=130); plt.close(fig)

    wk = w[(w.alerts_A_no_orders > 0) | (w.alerts_B_orders_no_item_sales > 0)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [3, 1]})
    x = np.arange(len(wk))
    ax[0].bar(x - .2, wk.alerts_A_no_orders, .4, color="#a50f15", label="A. no orders")
    ax[0].bar(x + .2, wk.alerts_B_orders_no_item_sales, .4, color="#6a51a3", label="B. orders, no observed item sales")
    ax[0].set_xticks(x, [f"w{v}" for v in wk.week]); ax[0].set_ylabel("store-weeks"); ax[0].legend(fontsize=8)
    ax[0].set_title("By week (only weeks with A or B; all in the ramp-up)")
    ax[1].bar(["A", "B"], [it.store_weeks[0], it.store_weeks[1]], color=["#a50f15", "#6a51a3"])
    for i, v in enumerate(it.store_weeks):
        ax[1].text(i, v, str(v), ha="center", va="bottom")
    ax[1].set_title("Total store-weeks")
    fig.suptitle("No-order weeks vs orders-with-no-observed-item weeks")
    fig.tight_layout(); fig.savefig(fig_dir / "no_orders_vs_no_observed_items.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    dur = runs.duration_weeks.value_counts().reindex([1, 2, 3], fill_value=0)
    ax.bar(dur.index - .2, dur.values, .4, color="#a50f15", label="A. no-order episodes")
    ax.bar(np.array([1, 2]) + .2, [it.episodes_1_week[1], it.episodes_2_weeks[1]], .4, color="#6a51a3",
           label="B. no-observed-item episodes")
    for xv, v in zip(dur.index - .2, dur.values):
        ax.text(xv, v, str(v), ha="center", va="bottom")
    for xv, v in zip(np.array([1, 2]) + .2, [it.episodes_1_week[1], it.episodes_2_weeks[1]]):
        if v:
            ax.text(xv, v, str(int(v)), ha="center", va="bottom")
    ax.set_xticks([1, 2, 3]); ax.set_xlabel("consecutive weeks"); ax.set_ylabel("episodes"); ax.legend(fontsize=8)
    ax.set_title("Possible interruption duration distribution")
    fig.tight_layout(); fig.savefig(fig_dir / "interruption_duration_distribution.png", dpi=130); plt.close(fig)

    # ---------------------------------------------------------------- validation report (existing 10 results)
    v = D["val"].copy()
    v.insert(0, "check_id", v.check.str.split().str[0])
    v["check"] = v.check.str.split(n=1).str[1]
    v["source"] = "outputs/store_analysis/validation_checks.csv (Phase 7 run, src/analysis/validate_store_monitoring.py)"
    v.to_csv(out / "phase7_validation_report.csv", index=False)

    # ---------------------------------------------------------------- findings text
    st = act.activity_status.value_counts()
    # wording only: observed / observed_lower_bound cell counts read from the approved Phase 5 output (no calculation)
    cc = pd.read_csv(ROOT / cfg["paths"]["outputs"] / "preprocessing" / "class_counts.csv")
    cc = cc[cc.level.str.startswith("store x product")].set_index("class").total
    cc_obs, cc_lb = int(cc["observed"]), int(cc["observed_lower_bound"])
    txt = f"""PHASE 7 - STORE-WISE ZERO-SALES MONITORING: FINDINGS SUMMARY
Methodology: frozen Phase 3 v5, Sections 6 and 7.4. Data: provided FMCG transactional dataset (origin unverified).
Descriptive analysis only - no forecasting or classification model was trained.
All values below are read from the existing Phase 7 outputs in outputs/store_analysis/.

1. COVERAGE OF THE MONITORING
- Store-weeks: {len(m):,} (140 stores x 156 weeks); pre-activity: {int(m.pre_activity.sum())}; non-pre-activity: {len(act):,}.
- Activity-status breakdown: active {st.get('active', 0):,}; low_activity (sudden-drop flag) {st.get('low_activity', 0)}; possible_interruption_unknown_cause (no orders) {st.get('possible_interruption_unknown_cause', 0)}; pre_activity {int(m.pre_activity.sum())} (total {len(m):,}).
- Units sold (item-observed orders): {int(m.units_observed.sum()):,}; orders: {int(m.orders.sum()):,}.

2. ALERTS: {len(a)} in total (text: "Possible store-level issue or sales interruption.")
- A. No orders: {irows[0]['store_weeks']} store-weeks in {irows[0]['stores']} stores, weeks {irows[0]['first_week']}-{irows[0]['last_week']} ({irows[0]['first_week_start']} to {irows[0]['last_week_start']}), all in training and in the ramp-up.
  Episodes: {irows[0]['episodes']} ({irows[0]['episodes_1_week']} x 1 week, {irows[0]['episodes_2_weeks']} x 2 weeks, {irows[0]['episodes_3_weeks']} x 3 weeks); longest {irows[0]['max_duration_weeks']} weeks.
  Evidence: {irows[0]['possible_explanation']} possible explanation (ramp-up), {irows[0]['insufficient_evidence']} insufficient.
- B. Orders but no observed item sales: {irows[1]['store_weeks']} store-weeks in {irows[1]['stores']} stores, weeks {irows[1]['first_week']}-{irows[1]['last_week']} ({irows[1]['first_week_start']} to {irows[1]['last_week_start']}).
  Each week had a single order whose item rows are missing (ORDER_ITEM truncation): sales are unobservable, not zero.
  Evidence: {irows[1]['possible_explanation']} possible explanation (truncation + ramp-up; {irows[1]['holiday_weeks']} also holiday weeks).
- C. Sudden declines (heuristic flag): {len(c)} flags in {c.store_id.nunique()} stores (max {int(c.store_id.value_counts().max())} per store; {140 - c.store_id.nunique()} stores without flags);
  {int((c.split == 'train').sum())} train / {int((c.split == 'test').sum())} test; {int((c.week <= 45).sum())} ramp-up / {int((c.week > 45).sum())} post-ramp.
  Evidence: {int((c.evidence_class == 'Possible explanation').sum())} possible explanation (coverage < 90%: {sd.set_index('metric').value['evidence_mentions_item_coverage_below_90pct']}, holiday: {sd.set_index('metric').value['evidence_mentions_holiday']}, ramp-up: {sd.set_index('metric').value['evidence_mentions_ramp_up']});
  {int(c.evidence_class.str.startswith('Insufficient').sum())} insufficient evidence - cause unknown. {int(c.units_lower_bound_flag.sum())} flagged weeks have units that are lower bounds (k >= 1).
- Possible interruptions with insufficient evidence: 0 among A and B; the 77 alerts with insufficient evidence are all sudden-decline flags.

3. PERMUTATION CALIBRATION OF THE SUDDEN-DROP FLAG (methodology 7.4; seed {int(cal.seed)}, {int(cal.copies)} copies)
- Observed {int(cal.observed_flags)} flags ({cal.observed_rate_pct}% of {int(cal.evaluable_store_weeks):,} evaluable store-weeks) vs null mean {cal.null_mean_flags} (range {int(cal.null_min_flags)}-{int(cal.null_max_flags)}; {cal.null_mean_rate_pct}%); empirical p = {cal.empirical_p_one_sided}.
- Decision: {cal.decision}.
- Supplementary (interpretation only, post-ramp weeks 46-156): observed {int(sup.observed_flags)} vs null mean {sup.null_mean_flags} (range {int(sup.null_min_flags)}-{int(sup.null_max_flags)}); p = {sup.empirical_p_one_sided}.
  The sudden-decline flags occur at the rate expected from ordinary week-to-week fluctuation.

4. ZERO SALES AT PRODUCT LEVEL
- Median share of the 200 products with zero units per store-week: {zs.median_store_zero_product_pct[0]}% (mean {zs.mean_store_zero_product_pct[0]}%); train {zs.median_store_zero_product_pct[1]}%, test {zs.median_store_zero_product_pct[2]}%.
- Product cells: {zs.product_cells_with_sales[0]:,} with sales, {zs.product_cells_probable_zero[0]:,} probable zeros, {zs.product_cells_missing_not_zero[0]:,} missing (not zero) in store-weeks with orders.
  The {zs.product_cells_with_sales[0]:,} product cells with sales = {cc_obs:,} observed + {cc_lb:,} observed_lower_bound cells.

5. VALIDATION: {int((v.status == 'PASS').sum())} passed, {int((v.status == 'FAIL').sum())} failed (see phase7_validation_report.csv).

6. LIMITATIONS
- No store-opening or inventory records: no alert states a closure or a stock-out; causes are at most "possible explanations".
- ORDER_ITEM truncation: units in weeks with item-less orders are lower bounds; category B sales are unobservable.
- Permutation calibration is timing-free (destroys trend/seasonality); the post-ramp calibration is supplementary.
- Operational details of the flag and calibration were fixed before results (deviation D15). No threshold was changed.
"""
    (out / "phase7_findings_summary.txt").write_text(txt)

    # ---------------------------------------------------------------- consistency + existence checks
    checks = []
    def add(name, ok, detail=""):
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    add("weekly summary: alert totals = 260 and A/B/C = 86/13/161",
        (w.alerts_total.sum(), w.alerts_A_no_orders.sum(), w.alerts_B_orders_no_item_sales.sum(), w.alerts_C_sudden_drop.sum()) == (len(a), 86, 13, 161))
    add("weekly summary: units = 1,404,852 and orders = 356,242", (int(w.chain_units_observed.sum()), int(w.chain_orders.sum())) == (1_404_852, 356_242))
    add("zero-sales summary: train + test store-weeks = all; ramp + post = all",
        zs.store_weeks[1] + zs.store_weeks[2] == zs.store_weeks[0] == zs.store_weeks[3] + zs.store_weeks[4])
    add("sudden-drop summary matches calibration file and alerts (161 flags)",
        int(sd.set_index("metric").value["flags_total"]) == int(cal.observed_flags) == 161)
    add("interruption episodes: durations sum to 86 no-order store-weeks", int(runs.duration_weeks.sum()) == 86)
    add("validation report reproduces the existing 10 results (10 PASS)", len(v) == 10 and (v.status == "PASS").all())
    files = ["weekly_monitoring_summary.csv", "zero_sales_summary.csv", "sudden_drop_summary.csv", "interruption_summary.csv",
             "interruption_episodes.csv", "phase7_validation_report.csv", "phase7_findings_summary.txt",
             "figures/weekly_total_sales_trend.png", "figures/no_orders_vs_no_observed_items.png",
             "figures/interruption_duration_distribution.png"]
    for f in files:
        p = out / f
        ok = p.exists() and p.stat().st_size > 0
        if ok and f.endswith(".csv"):
            ok = len(pd.read_csv(p)) > 0
        add(f"file exists and contains data: {f}", ok, f"{p.stat().st_size:,} bytes" if p.exists() else "missing")
    ck = pd.DataFrame(checks)
    ck.to_csv(out / "phase7_output_completion_checks.csv", index=False)
    if verbose:
        for _, r in ck.iterrows():
            print(f"[{r.status}] {r.check}" + (f"  ({r.detail})" if r.detail else ""))
        print(f"\nOutput completion: {(ck.status == 'PASS').sum()} passed, {(ck.status == 'FAIL').sum()} failed")
    return {"weekly": w, "zero": zs, "sudden": sd, "interruption": it, "runs": runs, "validation": v, "checks": ck}


if __name__ == "__main__":
    build()
