"""Design preview of the 7 Power BI pages, rendered with matplotlib from the SAME dashboard CSVs.
This is NOT a Power BI screenshot (no PBIX could be produced in this environment)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from src.final.model_tables import I

D = I / "PowerBI/data"
NOTE = "Design preview rendered with Python from the dashboard CSV files - NOT a Power BI screenshot"


def page(pdf, title, fn):
    fig = plt.figure(figsize=(16, 9))
    fig.suptitle(title, fontsize=16, x=0.02, ha="left", fontweight="bold")
    fig.text(0.98, 0.965, NOTE, ha="right", fontsize=8, color="#a33")
    fn(fig)
    fig.text(0.02, 0.01, "Slicers in Power BI: Year | Month | Week | Store | Product | Category | Horizon | Model", fontsize=9, color="#555")
    pdf.savefig(fig); fig.savefig(I / f"PowerBI/preview_{title.split(' ')[1]}.png", dpi=80); plt.close(fig)


def kpi(fig, x, y, label, value):
    ax = fig.add_axes([x, y, 0.14, 0.1]); ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, color="#eef3f9")); ax.text(0.5, 0.62, value, ha="center", fontsize=15, fontweight="bold")
    ax.text(0.5, 0.2, label, ha="center", fontsize=8.5)


def main():
    s = pd.read_csv(D / "fact_sales_store_category_week.csv"); w = pd.read_csv(D / "dim_week.csv")
    s = s.merge(w, on="week")
    f = pd.read_csv(D / "fact_forecast_validation_fold3.csv")
    vm = pd.read_csv(D / "model_metrics_validation_fold3.csv"); c4 = f[f.model_id == "C4a"]
    pr = pd.read_csv(D / "fact_sales_product_week.csv")
    with PdfPages(I / "PowerBI/Dashboard_Design_Preview.pdf") as pdf:
        def p1(fig):
            wape = c4.abs_error.sum() / c4.actual.sum()
            for i, (l, v) in enumerate([("Total units (weeks 1-156)", f"{s.units.sum():,.0f}"), ("Stores", "140"), ("Products", f"{pr.product_id.nunique()}"),
                                        ("Categories", "10"), ("C4a WAPE (fold 3)", f"{wape:.4f}"), ("C4a MAE / RMSE", f"{c4.abs_error.mean():.3f} / {np.sqrt((c4.error**2).mean()):.3f}")]):
                kpi(fig, 0.02 + i * 0.163, 0.78, l, v)
            ax = fig.add_axes([0.05, 0.1, 0.9, 0.6])
            g = c4[c4.h == 1].groupby("target_week")[["actual", "forecast"]].sum()
            ax.plot(g.index, g.actual, "o-", label="Actual"); ax.plot(g.index, g.forecast, "s--", label="C4a forecast (h=1)")
            ax.set_title("Actual vs forecast - selected model C4a, validation fold 3, all store x category series"); ax.legend()
        page(pdf, "Page 1 Executive Overview", p1)

        def p2(fig):
            ax = fig.add_axes([0.05, 0.55, 0.42, 0.33]); g = s.groupby("week").units.sum(); ax.plot(g.index, g.values); ax.set_title("Weekly units")
            ax = fig.add_axes([0.55, 0.55, 0.42, 0.33]); g = s.groupby("month_name").units.sum(); ax.bar(range(len(g)), g.values); ax.set_title("Monthly units"); ax.set_xticks([])
            ax = fig.add_axes([0.05, 0.08, 0.25, 0.36]); g = s.groupby("category_id").units.sum().sort_values(); ax.barh(g.index, g.values); ax.set_title("Units by category")
            ax = fig.add_axes([0.37, 0.08, 0.25, 0.36]); g = s.groupby("year").units.sum(); ax.bar(g.index.astype(str), g.values); ax.set_title("Units by year (partial years at both ends)")
            ax = fig.add_axes([0.72, 0.08, 0.25, 0.36]); g = pr.groupby("product_id").units.sum().sort_values()
            gg = pd.concat([g.head(10), g.tail(10)]); ax.barh(gg.index, gg.values, color=["#a33"] * 10 + ["#2e5c8a"] * 10); ax.set_title("Bottom 10 (red) / top 10 (blue) products"); ax.tick_params(labelsize=6)
        page(pdf, "Page 2 Sales Analysis", p2)

        def p3(fig):
            hz = pd.read_csv(D / "model_wape_by_horizon_validation.csv")
            ax = fig.add_axes([0.05, 0.1, 0.42, 0.75])
            for m in ("C4a", "ENS21", "M2-L1", "M4", "M6", "M1"):
                h = hz[hz.model_id == m]; ax.plot(h.horizon.astype(int), h.WAPE, marker="o", label=m)
            ax.set_title("Validation WAPE by forecast horizon 1-12"); ax.legend(); ax.set_xlabel("horizon")
            ax = fig.add_axes([0.55, 0.1, 0.42, 0.75]); v = vm.sort_values("WAPE"); ax.barh(v.model_id, v.WAPE); ax.invert_yaxis(); ax.set_title("Validation WAPE by model (fold 3)")
        page(pdf, "Page 3 Forecast Analysis", p3)

        def p4(fig):
            m = pd.read_csv(D / "c4a_store_category_validation_metrics.csv")
            ax = fig.add_axes([0.05, 0.55, 0.42, 0.33]); g = m.groupby("volume_tercile")[["WAPE", "Bias"]].median().reindex(["low", "mid", "high"]); g.plot.bar(ax=ax); ax.set_title("C4a median series WAPE / bias by volume tercile")
            ax = fig.add_axes([0.55, 0.55, 0.42, 0.33]); ax.scatter(m.mean_units, m.WAPE, s=6); ax.set_xlabel("series mean units (weeks <= 113)"); ax.set_title("Series WAPE vs volume (C4a)")
            ax = fig.add_axes([0.05, 0.08, 0.42, 0.36]); ax.axis("off")
            t = pd.concat([m.nsmallest(5, "WAPE"), m.nlargest(5, "WAPE")])[["store_id", "category_id", "WAPE", "MAE", "RMSE", "Bias"]].round(3)
            ax.table(cellText=t.values, colLabels=t.columns, loc="center").scale(1, 1.3); ax.set_title("Best 5 / worst 5 store x category combinations")
            ax = fig.add_axes([0.55, 0.08, 0.42, 0.36]); fw = pd.read_csv(D / "phase23_foldwise_store_category.csv")
            fw = fw[fw.model.isin(["C4a (Phase 22)", "LightGBM-median alone", "D3_tercile_weights_with_tercile_scaling"]) & fw.fold.isin(["2", "3"])]
            fw.pivot(index="model", columns="fold", values="WAPE").plot.bar(ax=ax, rot=0); ax.set_ylim(0.38, 0.41); ax.set_title("Fold-wise WAPE (folds 2 and 3)"); ax.tick_params(labelsize=7)
        page(pdf, "Page 4 Store x Category Analysis", p4)

        def p5(fig):
            ax = fig.add_axes([0.05, 0.55, 0.42, 0.33]); z = s.groupby("week").apply(lambda x: (x.units == 0).mean(), include_groups=False); ax.plot(z.index, z.values); ax.set_title("Share of store x category weeks with zero units")
            ax = fig.add_axes([0.55, 0.55, 0.42, 0.33]); c = s.zclass_label.value_counts(); ax.barh(c.index, c.values); ax.set_title("Zero / missing classification (Phase 5)"); ax.tick_params(labelsize=7)
            ax = fig.add_axes([0.05, 0.08, 0.42, 0.36]); cov = pd.read_csv(D / "item_coverage_by_week.csv"); ax.plot(cov.week, cov.coverage); ax.set_title("Order-item coverage by week (truncated ORDER_ITEM)")
            ax = fig.add_axes([0.55, 0.08, 0.42, 0.36]); ax.axis("off"); q = pd.read_csv(D / "data_quality_facts.csv").head(8)
            ax.table(cellText=[[a[:55], str(b)[:28]] for a, b in zip(q["item"], q["value"])], colLabels=["item", "value"], loc="center").scale(1, 1.25)
        page(pdf, "Page 5 Demand and Zero-Sales Analysis", p5)

        def p6(fig):
            ax = fig.add_axes([0.03, 0.1, 0.94, 0.78]); ax.axis("off")
            t = vm.merge(pd.read_csv(D / "dim_model.csv")[["model_id", "final_status"]], on="model_id")[["model_id", "WAPE", "MAE", "RMSE", "MASE", "Bias", "final_status"]].sort_values("WAPE").round(4)
            tb = ax.table(cellText=t.values, colLabels=t.columns, loc="center"); tb.scale(1, 1.5); tb.auto_set_font_size(False); tb.set_fontsize(8)
            ax.set_title("Model comparison - fold-3 validation (common rows). Test set B values are a separate, previously reused table.")
        page(pdf, "Page 6 Model Comparison", p6)

        def p7(fig):
            cm_ = pd.read_csv(D / "confusion_matrix_long.csv"); th = json.load(open(D / "classification_thresholds.json"))
            for i, m in enumerate(["C4a", "ENS21", "M4"]):
                ax = fig.add_axes([0.04 + i * 0.32, 0.3, 0.27, 0.5])
                M = cm_[cm_.model_id == m].pivot(index="actual_level", columns="predicted_level", values="count").loc[["Low", "Medium", "High"], ["Low", "Medium", "High"]]
                R = M.div(M.sum(1), axis=0); ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
                for a in range(3):
                    for b in range(3):
                        ax.text(b, a, f"{R.iloc[a, b]:.2f}", ha="center", va="center")
                ax.set_xticks(range(3)); ax.set_xticklabels(M.columns); ax.set_yticks(range(3)); ax.set_yticklabels(M.index); ax.set_title(f"{m} (row %)")
            fig.text(0.04, 0.15, f"Thresholds from training weeks 1-113: Low <= {th['t1']:.0f}, Medium {th['t1']:.0f}-{th['t2']:.0f}, High > {th['t2']:.0f} units. Supplementary - not forecasting accuracy.", fontsize=11)
        page(pdf, "Page 7 Demand Classification", p7)
    print("ok")


if __name__ == "__main__":
    main()
