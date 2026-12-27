"""Power BI data package: flat CSV tables (star schema) built from saved project outputs only.
Run: python -m src.final.powerbi_data -> integration_final/PowerBI/data/*.csv"""
import json
import shutil

import numpy as np
import pandas as pd

from src.final.model_tables import I, T, NAME
from src.models import common as cm

O = I / "PowerBI" / "data"
O.mkdir(parents=True, exist_ok=True)
R = cm.ROOT


def main():
    weeks = pd.DataFrame({"week": range(1, 157)})
    weeks["week_start_date"] = pd.Timestamp("2023-02-26") + pd.to_timedelta((weeks.week - 1) * 7, unit="D")
    weeks["year"] = weeks.week_start_date.dt.year
    weeks["month"] = weeks.week_start_date.dt.month
    weeks["month_name"] = weeks.week_start_date.dt.strftime("%Y-%m")
    weeks["period"] = np.select([weeks.week <= 125, weeks.week >= 126], ["training (1-125)", "test (126-156; previously reused, not rescored)"], "")
    weeks["validation_fold"] = pd.cut(weeks.week, [0, 89, 101, 113, 125, 156], labels=["train only", "fold 1", "fold 2", "fold 3", "test"]).astype(str)
    weeks.to_csv(O / "dim_week.csv", index=False)
    st = pd.read_csv(R / "data/raw/STORE.csv"); st.to_csv(O / "dim_store.csv", index=False)
    pd.read_csv(R / "data/raw/CATEGORY.csv").to_csv(O / "dim_category.csv", index=False)
    pd.read_csv(R / "data/raw/PRODUCT.csv").to_csv(O / "dim_product.csv", index=False)
    pn = pd.read_parquet(R / "data/processed/panel_store_category.parquet", columns=["store_id", "category_id", "week", "y", "zclass_label", "is_missing"])
    pn.rename(columns={"y": "units"}).to_csv(O / "fact_sales_store_category_week.csv", index=False)
    pp = pd.read_parquet(R / "data/processed/panel_product.parquet", columns=["product_id", "week", "y", "zclass_label"])
    pp.rename(columns={"y": "units"}).to_csv(O / "fact_sales_product_week.csv", index=False)
    V = []
    for f in sorted((I / "Individual_Model_Outputs/validation_forecasts_fold3").glob("*.csv")):
        d = pd.read_csv(f)
        d.insert(0, "model_id", f.name.split("_fold3")[0])
        V.append(d)
    V = pd.concat(V, ignore_index=True)
    V["abs_error"] = (V.forecast - V.actual).abs()
    V["error"] = V.forecast - V.actual
    V.round(4).to_csv(O / "fact_forecast_validation_fold3.csv", index=False)
    inv = pd.read_csv(T / "model_inventory.csv"); inv.to_csv(O / "dim_model.csv", index=False)
    pd.read_csv(T / "validation_fold3_metrics.csv").to_csv(O / "model_metrics_validation_fold3.csv", index=False)
    pd.read_csv(T / "test_setB_metrics_previously_reused.csv").to_csv(O / "model_metrics_testB_previously_reused.csv", index=False)
    pd.read_csv(T / "ranking_multilevel_testB_previously_reused.csv").to_csv(O / "model_metrics_multilevel_testB_previously_reused.csv", index=False)
    pd.read_csv(T / "phase23_foldwise_store_category.csv").to_csv(O / "phase23_foldwise_store_category.csv", index=False)
    H = pd.read_csv(T / "validation_fold3_wape_by_horizon.csv").melt(id_vars="model_id", var_name="horizon", value_name="WAPE")
    H.to_csv(O / "model_wape_by_horizon_validation.csv", index=False)
    # C4a per store x category series (validation fold 3) incl. volume tercile
    c = V[V.model_id == "C4a"]
    from src.p22.common import series_profile
    prof = series_profile(113)[["sid", "mean_units", "zero_share", "volume_tercile", "demand_class"]]
    g = c.groupby(["sid", "store_id", "category_id"]).apply(lambda x: pd.Series({
        "actual_units": x.actual.sum(), "forecast_units": x.forecast.sum(), "WAPE": x.abs_error.sum() / x.actual.sum() if x.actual.sum() else np.nan,
        "MAE": x.abs_error.mean(), "RMSE": float(np.sqrt((x.error ** 2).mean())), "Bias": x.error.sum() / x.actual.sum() if x.actual.sum() else np.nan}),
        include_groups=False).reset_index().merge(prof, on="sid")
    g.round(4).to_csv(O / "c4a_store_category_validation_metrics.csv", index=False)
    cmd = I / "Confusion_Matrix_Outputs"
    S = pd.read_csv(cmd / "classification_metrics_summary.csv")
    long = []
    for r in S.itertuples():
        for a in ("Low", "Medium", "High"):
            for p in ("Low", "Medium", "High"):
                long.append({"model_id": r.model_id, "actual_level": a, "predicted_level": p, "count": getattr(r, f"C_{a}_{p}")})
    pd.DataFrame(long).to_csv(O / "confusion_matrix_long.csv", index=False)
    S.to_csv(O / "classification_metrics_summary.csv", index=False)
    pd.read_csv(cmd / "classification_metrics_per_class.csv").to_csv(O / "classification_metrics_per_class.csv", index=False)
    shutil.copy(cmd / "thresholds.json", O / "classification_thresholds.json")
    for src, dst in (("outputs/store_analysis/zero_sales_summary.csv", "store_zero_sales_summary.csv"),
                     ("outputs/store_analysis/interruption_summary.csv", "store_interruption_summary.csv"),
                     ("outputs/store_analysis/weekly_monitoring_summary.csv", "store_weekly_monitoring_summary.csv"),
                     ("outputs/product_analysis/product_zero_sales_summary.csv", "product_zero_sales_summary.csv"),
                     ("outputs/product_analysis/root_cause_summary.csv", "product_root_cause_summary.csv"),
                     ("outputs/p22/data_quality/item_coverage_by_week.csv", "item_coverage_by_week.csv"),
                     ("outputs/p22/report/data_quality_facts.csv", "data_quality_facts.csv"),
                     ("outputs/p22/diagnosis/by_demand_class.csv", "ens21_validation_by_demand_class.csv")):
        shutil.copy(R / src, O / dst)
    sizes = {p.name: p.stat().st_size for p in sorted(O.glob("*"))}
    json.dump(sizes, open(I / "PowerBI" / "data_manifest.json", "w"), indent=1)
    print(len(sizes), sum(sizes.values()) / 1e6, "MB")


if __name__ == "__main__":
    main()
