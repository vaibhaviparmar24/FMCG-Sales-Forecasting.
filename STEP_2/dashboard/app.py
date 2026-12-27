"""FMCG Sales Forecasting - Streamlit dashboard (Phase 16).

Reads only saved project outputs (no model is trained or re-run here).
Run from the project folder (virtual environment active):   streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs"
st.set_page_config(page_title="FMCG Sales Forecasting", layout="wide")


@st.cache_data
def csv(p):
    p = O / p
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data
def panel():
    p = pd.read_parquet(ROOT / "data/processed/panel_store_category.parquet", columns=["store_id", "category_id", "week", "y", "zclass_label"])
    return p.astype({"store_id": str, "category_id": str})


@st.cache_data
def keys():
    p = panel()
    k = p[["store_id", "category_id"]].drop_duplicates().sort_values(["store_id", "category_id"]).reset_index(drop=True)
    k["sid"] = np.arange(len(k))
    return k


@st.cache_data
def forecasts(model):
    fs = sorted((O / "forecasts/store_category/E1").glob(f"{model}__seed*.parquet"))
    return pd.read_parquet(fs[0]) if fs else pd.DataFrame()


st.title("FMCG Sales Forecasting — store × category weekly forecasts")
st.caption("Provided FMCG transactional dataset (origin unverified). Test period weeks 126–156 (2025-07-20 to 2026-02-15). "
           "All figures are read from executed project outputs.")
tabs = st.tabs(["Model comparison", "Forecast explorer", "Error breakdown", "Explainability",
                "Store zero-sales monitoring", "Product root-cause", "Data quality",
                "Phase 19: tuning & ensemble (D31)"])

with tabs[0]:
    S = csv("metrics/e1_summary.csv")
    if len(S):
        v = st.selectbox("Evaluation view", sorted(S.view.unique()), index=sorted(S.view.unique()).index("B") if "B" in set(S.view) else 0)
        show = S[S.view == v].sort_values("WAPE_mean")
        st.dataframe(show.round(4), width="stretch", hide_index=True)
        st.altair_chart(alt.Chart(show).mark_bar().encode(x=alt.X("WAPE_mean:Q", title="WAPE (mean over seeds)"),
                                                         y=alt.Y("model:N", sort="x"), tooltip=list(show.columns[:6])),
                        width="stretch")
    R = csv("statistics/inference_e1.csv")
    if len(R):
        st.subheader("Proposed model vs each comparator (store-cluster bootstrap, two-way cluster test, Holm)")
        st.dataframe(R[["seed_A", "A", "B", "delta", "ci_lo", "ci_hi", "p_boot_holm", "p_2way_holm", "reliability_ratio",
                        "dm_p", "win_rate_origins", "grade_this_seed", "grade_final_all_seeds"]].round(4),
                     width="stretch", hide_index=True)
        st.caption("Δ = WAPE(proposed) − WAPE(comparator); negative favours the proposed model. Grades A/B/C apply within the "
                   "test period only (frozen methodology 9.2).")

with tabs[1]:
    k = keys()
    c1, c2, c3 = st.columns(3)
    store = c1.selectbox("Store", sorted(k.store_id.unique()))
    cat = c2.selectbox("Category", sorted(k.category_id.unique()))
    origin = c3.slider("Forecast origin (last observed week)", 125, 155, 125)
    models = st.multiselect("Models", ["M1", "M2", "M3", "M4", "M5", "M6", "M7"], default=["M2", "M6", "M7"])
    sid = int(k[(k.store_id == store) & (k.category_id == cat)].sid.iloc[0])
    p = panel()
    a = p[(p.store_id == store) & (p.category_id == cat) & (p.week >= 90)][["week", "y"]].assign(series="actual")
    lines = [a.rename(columns={"y": "units"})]
    band = None
    for m in models:
        F = forecasts(m)
        if len(F):
            f = F[(F.sid == sid) & (F.origin == origin)].sort_values("h")
            lines.append(pd.DataFrame({"week": origin + f.h, "units": f.yhat, "series": m}))
            if m in ("M6", "M7") and "q10" in f:
                band = pd.DataFrame({"week": origin + f.h, "lo": f.q10, "hi": f.q90})
    L = pd.concat(lines)
    ch = alt.Chart(L).mark_line(point=True).encode(x="week:Q", y="units:Q", color="series:N", tooltip=["week", "units", "series"])
    if band is not None:
        ch = alt.Chart(band).mark_area(opacity=0.15).encode(x="week:Q", y="lo:Q", y2="hi:Q") + ch
    st.altair_chart(ch.properties(height=380), width="stretch")
    st.caption("Shaded band: P10–P90 of the last quantile model selected. Missing-class weeks have no actual value.")
    if band is not None:
        recent = a[a.week.between(origin - 3, origin)].y.mean()
        st.info(f"Restocking signal (forecast-based only; no inventory data exists): P90 over the next weeks averages "
                f"{band.hi.mean():.1f} units vs a recent 4-week average of {recent:.1f} units "
                f"({(band.hi.mean() / recent - 1) * 100:+.0f}%).")

with tabs[2]:
    Bd = csv("metrics/e1_breakdowns.csv")
    if len(Bd):
        dim = st.selectbox("Dimension", sorted(Bd.dimension.unique()))
        d = Bd[Bd.dimension == dim]
        st.altair_chart(alt.Chart(d).mark_bar().encode(x=alt.X("level:N"), y="WAPE:Q", color="model:N", xOffset="model:N",
                                                       tooltip=["model", "level", "WAPE", "rows"]).properties(height=380),
                        width="stretch")
    tb = csv("metrics/truncation_bias.csv")
    if len(tb):
        st.subheader("Truncation bias (ORDER_ITEM coverage)")
        st.dataframe(tb.round(4), hide_index=True, width="stretch")

with tabs[3]:
    a, b = st.columns(2)
    s2 = csv("explainability/M2_shap_importance.csv")
    if len(s2):
        a.subheader("M2 LightGBM — mean |SHAP|")
        a.altair_chart(alt.Chart(s2.head(20)).mark_bar().encode(x="mean_abs_shap:Q", y=alt.Y("feature:N", sort="-x")),
                       width="stretch")
    tw = csv("explainability/M6_TFT_variable_selection_weights.csv")
    if len(tw):
        b.subheader("M6 TFT — variable-selection weights")
        blk = b.selectbox("Block", sorted(tw.block.unique()))
        b.altair_chart(alt.Chart(tw[tw.block == blk].head(20)).mark_bar().encode(x="weight:Q", y=alt.Y("variable:N", sort="-x")),
                       width="stretch")
    st.caption("Price and promotion relationships are associations, not elasticities or causal effects (methodology 10).")
    for f in ("M2_shap_summary.png", "M7_corrector_shap_summary.png"):
        if (O / "explainability" / f).exists():
            st.image(str(O / "explainability" / f), caption=f)

with tabs[4]:
    A = csv("store_analysis/store_alerts.csv")
    if len(A):
        st.dataframe(A.head(500), width="stretch", hide_index=True)
    st.caption("No store closure or stock-out is claimed: the dataset has no store-opening or inventory records.")

with tabs[5]:
    s = csv("product_analysis/product_zero_sales_summary.csv")
    if len(s):
        st.dataframe(s, width="stretch", hide_index=True)
    t = csv("product_analysis/root_cause_table.csv")
    st.write(f"Root-cause table rows: {len(t)} — no store × product finding passed a statistical test after FDR control "
             "and no heuristic flag was distinguishable from chance (Phase 8, with D22).")
    lc = csv("product_analysis/product_lifecycle_tests.csv")
    if len(lc):
        st.dataframe(lc[["product_id", "category_id", "S", "Z", "q_bh", "sen_slope", "declining"]].round(4), hide_index=True)

with tabs[6]:
    ctx = O / "metrics/context.json"
    if ctx.exists():
        st.json(json.load(open(ctx)))
    sw = pd.read_parquet(ROOT / "data/processed/store_week.parquet", columns=["week", "item_coverage"])
    st.altair_chart(alt.Chart(sw.groupby("week").item_coverage.mean().reset_index()).mark_line().encode(
        x="week:Q", y=alt.Y("item_coverage:Q", scale=alt.Scale(domain=[0.7, 1.0]))).properties(height=300),
        width="stretch")
    st.caption("ORDER_ITEM was truncated at 1,048,575 rows; positive units in affected store-weeks are lower bounds.")

with tabs[7]:
    st.subheader("Phase 19 (deviation D31) - separate, labelled post-hoc experiment")
    st.caption("All choices were made on fold-3 validation data and frozen in outputs/p19/selection.json before the test set was "
               "scored once. E1 results (other tabs) are unchanged and remain the primary results. No accuracy = 100 - WAPE is shown.")
    V = csv("p19/validation_selection.csv")
    if len(V):
        st.markdown("**Validation (fold 3) - candidates and selection**")
        st.dataframe(V.round(4), width="stretch", hide_index=True)
    W = csv("p19/ensemble_weights.csv")
    if len(W):
        st.markdown("**Ensemble weights (fitted on validation only) and split-half check**")
        st.dataframe(W.round(4), width="stretch", hide_index=True)
    T = csv("p19/test_summary_report.csv")
    if len(T):
        st.markdown("**Test set B (scored once after freezing), mean over seeds**")
        st.dataframe(T.round(4), width="stretch", hide_index=True)
        st.altair_chart(alt.Chart(T).mark_bar().encode(x=alt.X("WAPE:Q", scale=alt.Scale(domain=[0.40, 0.66])),
                                                      y=alt.Y("model:N", sort="x"), tooltip=["model", "WAPE", "MAE", "RMSE", "Bias"]),
                        width="stretch")
        st.caption("MAPE is computed on weeks with actual > 0 only (zero-sales weeks excluded; share shown). Bias = sum(forecast - actual) / sum(actual).")
    I = csv("p19/ensemble_inference_summary.csv")
    if len(I):
        st.markdown("**Ensemble vs each model** (dWAPE < 0 favours the ensemble; final grade over 3 seeds)")
        st.dataframe(I.round(4), width="stretch", hide_index=True)
    C = csv("p19/tuned_vs_original_inference.csv")
    if len(C):
        st.markdown("**Tuned (P19) vs original (E1) version of the same model**")
        st.dataframe(C[["A", "seed_A", "WAPE_A", "WAPE_B", "delta", "ci_lo", "ci_hi", "p_boot_holm", "p_2way_holm",
                        "grade_this_seed"]].round(4), width="stretch", hide_index=True)
