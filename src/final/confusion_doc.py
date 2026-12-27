"""Writes the markdown source of Demand_Classification_Confusion_Matrices.pdf from the saved confusion outputs."""
import json

import pandas as pd

from src.final.model_tables import I, NAME

O = I / "Confusion_Matrix_Outputs"


def main():
    th = json.load(open(O / "thresholds.json"))
    R = pd.read_csv(O / "classification_metrics_summary.csv")
    R[["model_id", "classification_accuracy", "macro_precision", "macro_recall", "macro_F1", "weighted_F1",
       "low_predicted_as_medium_or_high", "high_predicted_as_low_or_medium"]].round(4).to_csv(O / "summary_for_report.csv", index=False)
    P = pd.read_csv(O / "classification_metrics_per_class.csv")
    sup = P.drop_duplicates("class").set_index("class").support
    best = R.iloc[0]
    md = ["# Supplementary Demand-Level Classification and Confusion Matrices", "",
          "**This analysis is supplementary.** This is a regression (sales forecasting) project, so the primary metrics remain WAPE, MAE, RMSE, MASE and bias. Classification accuracy below is **not** forecasting accuracy.", "",
          "## 1. Method",
          f"- **Thresholds:** the tertiles of all observed store × category weekly units in **training weeks 1–113**, which is the training data of validation fold 3. {th['n_training_values']:,} values were used, and missing weeks were excluded.",
          f"- **Cut-offs:** t1 = {th['t1']:.0f} units and t2 = {th['t2']:.0f} units. **Low**: y ≤ {th['t1']:.0f}; **Medium**: {th['t1']:.0f} < y ≤ {th['t2']:.0f}; **High**: y > {th['t2']:.0f}.",
          f"- **Training class shares:** Low {th['training_class_shares']['Low']:.1%}, Medium {th['training_class_shares']['Medium']:.1%}, High {th['training_class_shares']['High']:.1%}. Sales are integers, so ties at the cut-offs make the tertiles unequal.",
          "- **Frozen first:** the thresholds were fixed before any validation row was classified. The same rule is applied to the actual values and to the point forecasts.",
          f"- **Evaluation rows:** the common fold-3 validation rows (origins 113–124, targets 114–125), n = {int(R.n.iloc[0]):,} for every model.",
          f"- **Validation class mix:** Low {sup['Low']:,}, Medium {sup['Medium']:,}, High {sup['High']:,}. The mix differs from training because the stores ramp up early in the history.",
          "- **Forecast files:** seed 42 (seed 0 for M1, deterministic LightGBM runs for M2 variants). The forecast files used are in `Individual_Model_Outputs/validation_forecasts_fold3/`.",
          "- **Not evaluated:** the two reconciliation variants (ENS21-REC, M4-REC) have no validation forecasts, so no confusion matrix is computed for them. **Test weeks were not used.**", "",
          "## 2. Summary",
          "[[table:integration_final/Confusion_Matrix_Outputs/summary_for_report.csv||Table 1 Classification metrics (sorted by macro-F1)]]", "",
          f"- **Best macro-F1:** {best.model_id} ({NAME[best.model_id]}), macro-F1 {best.macro_F1:.3f}, classification accuracy {best.classification_accuracy:.3f}, followed by C4a. The volume-tercile scaling lowers small-series forecasts, so more weeks are placed in the Low class correctly.",
          "- **High demand is the best-recognised class** (recall 0.46–0.65 for the learned models). Between 35 % and 54 % of high-demand weeks are still predicted as Medium or Low, so high demand is often under-classified.",
          "- **Low demand is the most confused class.** Median and mean point forecasts are smooth, and they rarely fall to ≤ 4 units even when the actual week is low. LightGBM (M2, M2-P19, M2-L1) almost never predicts Low (recall ≤ 0.003); ENS21 has a Low recall of 0.09.",
          "- **The weak models score higher on this view than their WAPE suggests.** The seasonal naive (M1) and the base-paper model (M5) copy noisy past values, so they predict the Low class more often. Their macro-F1 (about 0.42–0.43) is above LightGBM's, even though their WAPE is much worse (0.58–0.61 vs 0.41).",
          "- **Classification accuracy and forecast error rank models differently.** A model can classify the demand level better while having a larger forecasting error. These matrices therefore describe how forecasts fall around fixed demand bands; they are not used for model selection.", "",
          "[[table:integration_final/Confusion_Matrix_Outputs/classification_metrics_per_class.csv||Table 2 Per-class precision, recall, F1 and support]]", "", "[[pagebreak]]", "## 3. Confusion-matrix heatmaps (actual rows, predicted columns)"]
    for k, mid in enumerate(R.model_id, 1):
        md += [f"[[fig:integration_final/Confusion_Matrix_Outputs/heatmaps/{mid}_confusion_matrix.png|Figure {k}. {mid} — {NAME[mid]}]]", ""]
    open(I / "docs/Demand_Classification_Confusion_Matrices.md", "w").write("\n".join(md))


if __name__ == "__main__":
    main()
