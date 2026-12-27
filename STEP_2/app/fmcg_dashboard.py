"""FMCG Sales Forecasting - final 7-page local dashboard (Streamlit).
Reads ONLY saved project outputs (PowerBI_Data_Package/data and results tables). Trains nothing, scores no test week.
Start: windows\\2_run_dashboard.bat   (or: python -m streamlit run app/fmcg_dashboard.py)"""
from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

HOME = Path(os.environ.get("FMCG_HOME", Path(__file__).resolve().parents[1]))
DATA = next((p for p in (HOME / "PowerBI_Data_Package/data", HOME / "integration_final/PowerBI/data") if p.exists()), HOME / "PowerBI_Data_Package/data")
TAB = next((p for p in (HOME / "results/tables", HOME / "integration_final/tables") if p.exists()), HOME / "results/tables")
st.set_page_config(page_title="FMCG Sales Forecasting", layout="wide")
alt.data_transformers.disable_max_rows()

ROLE = {"C4a": "SELECTED - store x category weekly WAPE objective (Phase 22, retained in Phase 23)",
        "ENS21": "RECOMMENDED for aggregated store / category / chain planning (unbiased)",
        "M2-L1": "LightGBM-median - lowest validation RMSE and absolute bias (comparison)",
        "D3": "REJECTED candidate (failed the frozen D35 rules)"}


@st.cache_data
def csv(name, folder="data"):
    p = (DATA if folder == "data" else TAB) / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data
def sales():
    s = csv("fact_sales_store_category_week.csv").merge(csv("dim_week.csv"), on="week")
    return s


@st.cache_data
def fc():
    return pd.read_csv(DATA / "fact_forecast_validation_fold3.csv", dtype={"model_id": "category", "store_id": "category", "category_id": "category"})


def metrics(d):
    if d.empty or d.actual.sum() == 0:
        return {}
    return {"WAPE": d.abs_error.sum() / d.actual.sum(), "MAE": d.abs_error.mean(), "RMSE": float(np.sqrt((d.error ** 2).mean())),
            "Bias": d.error.sum() / d.actual.sum(), "rows": len(d)}


def note():
    st.caption("Validation = fold 3 (origins 113-124, targets 114-125; same 108,371 rows for every model). Test set B (weeks 126-156) "
               "was scored in Phases 15-21 and reused - shown only as documentation, never as independent evidence. "
               "100 - WAPE is a descriptive WAPE-based score, not forecasting accuracy.")


st.sidebar.title("FMCG Sales Forecasting")
page = st.sidebar.radio("Page", ["1 Executive Overview", "2 Sales Analysis", "3 Forecast Analysis", "4 Store x Category Analysis",
                                 "5 Demand and Zero Sales", "6 Model Comparison", "7 Demand Classification"])
st.sidebar.markdown("**Model roles**\n\n" + "\n\n".join(f"**{k}**: {v}" for k, v in ROLE.items()))
st.sidebar.caption("Provided FMCG transactional dataset (origin unverified). All figures read from saved project outputs.")

if page.startswith("1"):
    st.title("Executive Overview")
    s = sales(); vm = csv("model_metrics_validation_fold3.csv"); prod = csv("dim_product.csv")
    c = st.columns(4)
    c[0].metric("Total units (weeks 1-156)", f"{s.units.sum():,.0f}"); c[1].metric("Stores", s.store_id.nunique())
    c[2].metric("Products", len(prod)); c[3].metric("Categories", s.category_id.nunique())
    r = vm.set_index("model_id").loc["C4a"]
    st.subheader("Selected model: C4a (store x category weekly WAPE)")
    c = st.columns(5)
    c[0].metric("WAPE (fold 3)", f"{r.WAPE:.4f}"); c[1].metric("MAE", f"{r.MAE:.3f}"); c[2].metric("RMSE", f"{r.RMSE:.3f}")
    c[3].metric("MASE", f"{r.MASE:.3f}"); c[4].metric("Bias", f"{r.Bias:+.3f}")
    po = pd.read_csv(HOME / "outputs/p23/validation_comparison_overall_folds2_3.csv").set_index("candidate").loc["REF_C4a", "WAPE"]
    st.info(f"Pooled validation folds 2-3: WAPE {po:.4f} -> descriptive score 100 x (1 - WAPE) = {100 * (1 - po):.2f} "
            "(WAPE-based, NOT standard forecasting accuracy). C4a under-forecasts small series (bias about -0.04); "
            "for aggregated store / category / chain planning use ENS21 (test-B WAPE 0.4176, bias +0.0006).")
    f = fc(); f = f[(f.model_id.isin(["C4a", "ENS21"])) & (f.h == 1)]
    g = f.groupby(["target_week", "model_id"], observed=True)[["actual", "forecast"]].sum().reset_index()
    a = g[g.model_id == "C4a"][["target_week", "actual"]].assign(series="Actual").rename(columns={"actual": "units"})
    b = g[["target_week", "forecast", "model_id"]].rename(columns={"forecast": "units", "model_id": "series"})
    st.altair_chart(alt.Chart(pd.concat([a, b])).mark_line(point=True).encode(x="target_week:O", y="units:Q", color="series:N")
                    .properties(title="Actual vs forecast, all 1,400 series, horizon 1 (validation weeks 114-125)", height=320), width="stretch")
    note()

elif page.startswith("2"):
    st.title("Sales Analysis")
    s = sales()
    c = st.columns(3)
    yrs = c[0].multiselect("Year", sorted(s.year.unique()), default=sorted(s.year.unique()))
    cats = c[1].multiselect("Category", sorted(s.category_id.unique()), default=sorted(s.category_id.unique()))
    stores = c[2].multiselect("Store (empty = all)", sorted(s.store_id.unique()))
    d = s[s.year.isin(yrs) & s.category_id.isin(cats) & (s.store_id.isin(stores) if stores else True)]
    st.altair_chart(alt.Chart(d.groupby("week_start_date").units.sum().reset_index()).mark_line().encode(x="week_start_date:T", y="units:Q")
                    .properties(title="Weekly units", height=260), width="stretch")
    c = st.columns(2)
    c[0].altair_chart(alt.Chart(d.groupby("month_name").units.sum().reset_index()).mark_bar().encode(x="month_name:O", y="units:Q")
                      .properties(title="Monthly units", height=260), width="stretch")
    c[1].altair_chart(alt.Chart(d.groupby("year").units.sum().reset_index()).mark_bar().encode(x="year:O", y="units:Q")
                      .properties(title="Yearly units (first and last year partial)", height=260), width="stretch")
    c = st.columns(2)
    c[0].altair_chart(alt.Chart(d.groupby("category_id").units.sum().reset_index()).mark_bar().encode(y=alt.Y("category_id:N", sort="-x"), x="units:Q")
                      .properties(title="Units by category", height=300), width="stretch")
    t = d.groupby("store_id").units.sum().nlargest(20).reset_index()
    c[1].altair_chart(alt.Chart(t).mark_bar().encode(y=alt.Y("store_id:N", sort="-x"), x="units:Q").properties(title="Top 20 stores", height=300), width="stretch")
    p = csv("fact_sales_product_week.csv").merge(csv("dim_product.csv"), on="product_id")
    tot = p.groupby(["product_id", "sku_name", "category_id"]).units.sum().reset_index()
    c = st.columns(2)
    c[0].write("**Top 10 products**"); c[0].dataframe(tot.nlargest(10, "units"), hide_index=True)
    c[1].write("**Bottom 10 products**"); c[1].dataframe(tot.nsmallest(10, "units"), hide_index=True)

elif page.startswith("3"):
    st.title("Forecast Analysis (validation fold 3)")
    f = fc(); models = list(f.model_id.cat.categories)
    c = st.columns(3)
    ms = c[0].multiselect("Models", models, default=[m for m in ["C4a", "ENS21", "M2-L1", "M4", "M6"] if m in models])
    hs = c[1].multiselect("Forecast horizon (weeks ahead)", list(range(1, 13)), default=list(range(1, 13)))
    cats = c[2].multiselect("Category (empty = all)", sorted(f.category_id.cat.categories))
    d = f[f.model_id.isin(ms) & f.h.isin(hs) & (f.category_id.isin(cats) if cats else True)]
    rows = [{"model": m, **metrics(d[d.model_id == m])} for m in ms]
    st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")
    g = d.groupby(["model_id", "target_week"], observed=True)[["actual", "forecast"]].sum().reset_index()
    act = d[d.model_id == ms[0]].groupby("target_week").actual.sum().reset_index().assign(model_id="Actual").rename(columns={"actual": "units"}) if ms else pd.DataFrame()
    st.altair_chart(alt.Chart(pd.concat([act, g[["model_id", "target_week", "forecast"]].rename(columns={"forecast": "units"})]))
                    .mark_line(point=True).encode(x="target_week:O", y="units:Q", color="model_id:N")
                    .properties(title="Actual vs forecast (sum over selected rows)", height=320), width="stretch")
    hz = csv("model_wape_by_horizon_validation.csv")
    st.altair_chart(alt.Chart(hz[hz.model_id.isin(ms)]).mark_line(point=True).encode(x="horizon:O", y=alt.Y("WAPE:Q", scale=alt.Scale(zero=False)), color="model_id:N")
                    .properties(title="Validation WAPE by forecast horizon 1-12", height=300), width="stretch")
    note()

elif page.startswith("4"):
    st.title("Store x Category Analysis - selected model C4a")
    m = csv("c4a_store_category_validation_metrics.csv")
    c = st.columns(3)
    terc = c[0].multiselect("Volume tercile", ["low", "mid", "high"], default=["low", "mid", "high"])
    cats = c[1].multiselect("Category", sorted(m.category_id.unique()), default=sorted(m.category_id.unique()))
    d = m[m.volume_tercile.isin(terc) & m.category_id.isin(cats)]
    k = st.columns(4)
    k[0].metric("Series shown", len(d)); k[1].metric("Median series WAPE", f"{d.WAPE.median():.3f}")
    k[2].metric("Median MAE", f"{d.MAE.median():.2f}"); k[3].metric("Median bias", f"{d.Bias.median():+.3f}")
    g = m.groupby("volume_tercile")[["WAPE", "Bias"]].median().reindex(["low", "mid", "high"]).reset_index()
    c = st.columns(2)
    c[0].altair_chart(alt.Chart(g.melt("volume_tercile")).mark_bar().encode(x="volume_tercile:N", y="value:Q", color="variable:N", xOffset="variable:N")
                      .properties(title="Median series WAPE and bias by volume tercile", height=280), width="stretch")
    c[1].altair_chart(alt.Chart(d).mark_circle(size=25).encode(x=alt.X("mean_units:Q", title="mean weekly units (weeks <= 113)"), y="WAPE:Q",
                      color="volume_tercile:N", tooltip=["store_id", "category_id", "WAPE", "Bias"]).properties(title="Series WAPE vs volume", height=280), width="stretch")
    c = st.columns(2)
    c[0].write("**Best 10 combinations (lowest WAPE)**"); c[0].dataframe(d.nsmallest(10, "WAPE")[["store_id", "category_id", "WAPE", "MAE", "RMSE", "Bias"]].round(3), hide_index=True)
    c[1].write("**Worst 10 combinations (highest WAPE)**"); c[1].dataframe(d.nlargest(10, "WAPE")[["store_id", "category_id", "WAPE", "MAE", "RMSE", "Bias"]].round(3), hide_index=True)
    st.altair_chart(alt.Chart(d).mark_bar().encode(x=alt.X("Bias:Q", bin=alt.Bin(maxbins=40)), y="count()").properties(title="Bias distribution across series", height=220), width="stretch")
    fw = csv("phase23_foldwise_store_category.csv")
    fw = fw[fw.fold.astype(str).isin(["2", "3"])]
    st.altair_chart(alt.Chart(fw).mark_bar().encode(x=alt.X("model:N", sort="y"), y=alt.Y("WAPE:Q", scale=alt.Scale(domain=[0.38, 0.41])), color="fold:N", xOffset="fold:N")
                    .properties(title="Phase 23 fold-wise validation WAPE (parameters fitted on earlier folds)", height=300), width="stretch")
    st.write("**Single store x category series**")
    c = st.columns(3)
    stc = c[0].selectbox("Store", sorted(m.store_id.unique())); cac = c[1].selectbox("Category ", sorted(m.category_id.unique()))
    hh = c[2].selectbox("Horizon", list(range(1, 13)))
    f = fc(); f = f[(f.store_id == stc) & (f.category_id == cac) & (f.h == hh) & f.model_id.isin(["C4a", "ENS21", "M2-L1", "D3"])]
    a = f[f.model_id == "C4a"][["target_week", "actual"]].rename(columns={"actual": "units"}).assign(model_id="Actual")
    st.altair_chart(alt.Chart(pd.concat([a, f[["target_week", "forecast", "model_id"]].rename(columns={"forecast": "units"})])).mark_line(point=True)
                    .encode(x="target_week:O", y="units:Q", color="model_id:N").properties(height=260), width="stretch")
    note()

elif page.startswith("5"):
    st.title("Demand and Zero-Sales Analysis")
    s = sales()
    z = s[s.units.notna()].groupby("week").apply(lambda x: (x.units == 0).mean(), include_groups=False).reset_index(name="zero_share")
    c = st.columns(2)
    c[0].altair_chart(alt.Chart(z).mark_line().encode(x="week:Q", y="zero_share:Q").properties(title="Share of observed store x category weeks with zero units", height=260), width="stretch")
    zc = s.zclass_label.value_counts().reset_index()
    c[1].altair_chart(alt.Chart(zc).mark_bar().encode(y=alt.Y("zclass_label:N", sort="-x"), x="count:Q").properties(title="Zero / missing classification (Phase 5); missing weeks are masked, never zero", height=260), width="stretch")
    c = st.columns(2)
    c[0].write("**Demand classes (Syntetos-Boylan) - ENS21 validation errors**"); c[0].dataframe(csv("ens21_validation_by_demand_class.csv").round(4), hide_index=True)
    cov = csv("item_coverage_by_week.csv")
    c[1].altair_chart(alt.Chart(cov).mark_line().encode(x="week:Q", y=alt.Y("coverage:Q", scale=alt.Scale(zero=False))).properties(title="Order-item coverage by week (truncated ORDER_ITEM export)", height=240), width="stretch")
    st.write("**Store interruption findings (Phase 7)**"); st.dataframe(csv("store_interruption_summary.csv"), hide_index=True)
    st.write("**Store zero-sales summary (Phase 7)**"); st.dataframe(csv("store_zero_sales_summary.csv"), hide_index=True)
    st.write("**Product zero-sales summary (Phase 8)**"); st.dataframe(csv("product_zero_sales_summary.csv"), hide_index=True)
    st.write("**Data-quality facts and limitations (Phase 22)**"); st.dataframe(csv("data_quality_facts.csv"), hide_index=True, width="stretch")
    st.caption("No store closure or stock-out is claimed: the data contain no inventory or opening-hours information.")

elif page.startswith("6"):
    st.title("Model Comparison")
    vm = csv("model_metrics_validation_fold3.csv").merge(csv("dim_model.csv")[["model_id", "family", "final_status", "decision_reason"]], on="model_id")
    vm["role"] = vm.model_id.map(ROLE).fillna("")
    st.subheader("Validation fold 3 (same rows for all models) - basis of all decisions")
    st.dataframe(vm[["model_id", "model", "family", "WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias", "final_status", "role"]].round(4), hide_index=True, width="stretch")
    st.altair_chart(alt.Chart(vm).mark_bar().encode(y=alt.Y("model_id:N", sort="x"), x=alt.X("WAPE:Q", scale=alt.Scale(domain=[0.35, 0.65])),
                    color=alt.condition(alt.FieldOneOfPredicate("model_id", ["C4a"]), alt.value("#2e7d32"), alt.value("#6b8bb5")))
                    .properties(title="Validation WAPE (fold 3)", height=380), width="stretch")
    st.subheader("Test set B - previously reused in Phases 15-21 (documentation only, not independent evidence)")
    st.dataframe(csv("model_metrics_testB_previously_reused.csv").drop(columns=["status"], errors="ignore").round(4), hide_index=True, width="stretch")
    st.subheader("Best model per aggregation level")
    st.dataframe(csv("best_model_per_level.csv", "tables"), hide_index=True, width="stretch")
    st.success("Final selection: C4a for store x category weekly WAPE (fold-3 0.4028; pooled folds 2-3 0.3985). "
               "ENS21 for aggregated planning. M2-L1: lowest validation RMSE (3.7755) and absolute bias (-0.006). "
               "D3 (0.4027) rejected: gain 0.0001 below the 0.001 threshold, worse on fold 2, CI includes 0, low-volume bias below -0.10.")
    note()

else:
    st.title("Demand Classification (supplementary)")
    th = json.load(open(DATA / "classification_thresholds.json"))
    st.info(f"Thresholds from training weeks 1-113 only: Low <= {th['t1']:.0f}, Medium {th['t1']:.0f}-{th['t2']:.0f}, High > {th['t2']:.0f} units per week. "
            "Applied identically to actual and forecast on the fold-3 validation rows. Classification accuracy is NOT forecasting accuracy.")
    S = csv("classification_metrics_summary.csv")
    mdl = st.selectbox("Model", list(S.model_id), index=list(S.model_id).index("C4a"))
    cm_ = csv("confusion_matrix_long.csv"); cm_ = cm_[cm_.model_id == mdl].copy()
    cm_["row_pct"] = cm_["count"] / cm_.groupby("actual_level")["count"].transform("sum")
    order = ["Low", "Medium", "High"]
    base = alt.Chart(cm_).encode(x=alt.X("predicted_level:N", sort=order), y=alt.Y("actual_level:N", sort=order))
    c = st.columns(2)
    c[0].altair_chart((base.mark_rect().encode(color=alt.Color("count:Q", scale=alt.Scale(scheme="blues"))) + base.mark_text().encode(text="count:Q"))
                      .properties(title=f"{mdl}: counts", height=300), width="stretch")
    c[1].altair_chart((base.mark_rect().encode(color=alt.Color("row_pct:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]))) + base.mark_text().encode(text=alt.Text("row_pct:Q", format=".2f")))
                      .properties(title=f"{mdl}: row-normalised (recall)", height=300), width="stretch")
    pc = csv("classification_metrics_per_class.csv")
    st.dataframe(pc[pc.model_id == mdl].round(3), hide_index=True)
    st.write("**All models**")
    st.dataframe(S[["model_id", "classification_accuracy", "macro_precision", "macro_recall", "macro_F1", "weighted_F1",
                    "low_predicted_as_medium_or_high", "high_predicted_as_low_or_medium"]].round(4), hide_index=True, width="stretch")
