"""Builds the three Excel workbooks from saved CSV outputs (runs with any Python that has pandas + openpyxl).
Run: python3 src/final/excel_build.py"""
import json
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
I, T, OUT = ROOT / "integration_final", ROOT / "integration_final/tables", ROOT / "outputs"
CMO = I / "Confusion_Matrix_Outputs"

DEFS = pd.DataFrame([
    ("WAPE", "sum |forecast - actual| / sum actual over the scored rows (primary metric; lower is better)"),
    ("MAE", "mean |forecast - actual| in units per store x category week"),
    ("RMSE", "sqrt(mean (forecast - actual)^2) in units"),
    ("MASE", "series MAE divided by the frozen training-period naive scale (mean absolute one-week change, weeks 1-125), averaged over series"),
    ("MAPE_pos", "mean |forecast - actual| / actual over rows with actual > 0 only (fraction; zero actuals excluded, share reported as MAPE_zero_share_excluded)"),
    ("Bias", "sum (forecast - actual) / sum actual; negative = under-forecasting"),
    ("Descriptive score", "100 x (1 - WAPE): a WAPE-based presentation number, NOT standard forecasting accuracy"),
    ("Validation fold 3", "origins 113-124, targets 114-125, training labels <= 113; common 108,371 rows; partly in-sample for early stopping / fitted weights (see notes)"),
    ("Test set B", "origins 125-144 x horizons 1-12 (targets 126-156); scored in Phases 15-21 and reused - not independent evidence; not read in Phases 22-23"),
    ("Classification accuracy", "share of rows whose forecast falls in the same demand band (Low/Medium/High, training-tertile thresholds) as the actual - supplementary, not forecasting accuracy"),
], columns=["term", "definition"])


def write(path, sheets):
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            for c in ws[1]:
                c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="E8EEF7"); c.alignment = Alignment(wrap_text=True, vertical="top")
            for i, col in enumerate(df.columns, 1):
                w = max([len(str(col))] + [len(str(v)) for v in df[col].head(200)]) + 2
                ws.column_dimensions[get_column_letter(i)].width = min(max(w, 8), 60)
            ws.freeze_panes = "A2"


def main():
    inv = pd.read_csv(T / "model_inventory.csv")
    val = pd.read_csv(T / "validation_fold3_metrics.csv")
    vs = pd.read_csv(T / "validation_fold3_metrics_by_seed.csv")
    tb = pd.read_csv(T / "test_setB_metrics_previously_reused.csv")
    orig = ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]
    oc = val[val.model_id.isin(orig)][["model_id", "model", "WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias"]].merge(
        tb[tb.model_id.isin(orig)][["model_id", "WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias"]], on="model_id", suffixes=("_validation_fold3", "_testB_previously_reused"))
    hv = pd.read_csv(T / "validation_fold3_wape_by_horizon.csv")
    ht = pd.read_csv(T / "test_setB_wape_by_horizon_previously_reused.csv")
    cms = pd.read_csv(CMO / "classification_metrics_summary.csv")
    counts, rown, coln = [], [], []
    for mid in cms.model_id:
        for kind, lst in (("counts", counts), ("row_normalised", rown), ("column_normalised", coln)):
            d = pd.read_csv(CMO / f"csv/{mid}_{kind}.csv").rename(columns={"Unnamed: 0": "actual"})
            d.insert(0, "model_id", mid); lst.append(d)
    sel23 = json.load(open(OUT / "p23/selection_p23.json")); sel22 = json.load(open(OUT / "p22/selection_p22.json"))
    final = pd.DataFrame([
        ("Store x category weekly (WAPE objective)", "C4a", "Selected in Phase 22 (all five D34 rules); retained in Phase 23 (no D35 candidate qualified)",
         "fold-3 WAPE 0.4028 (params from folds 1-2); pooled folds 2-3 WAPE 0.3985; bias -0.042 (fold 3), -0.049 (pooled)"),
        ("General-purpose / aggregated levels / unbiased", "ENS21 (or M2-L1)", "Best unscaled forecast; best at store/category/chain levels on previously reused test set B",
         "test-B WAPE 0.4176, bias +0.0006"),
        ("Rejected candidate", "D3", "Failed D35 rules: gain -0.0001 < 0.001 threshold, worse on fold 2, CI includes 0, low-volume bias < -0.10", "fold-3 WAPE 0.4027"),
        ("Descriptive score of C4a (pooled)", "C4a", "100 x (1 - 0.3985) = 60.15 (WAPE-based descriptive score, NOT accuracy)", ""),
        ("Phase 23 selection JSON", "", json.dumps(sel23)[:3000], ""), ("Phase 22 selection JSON", "", json.dumps(sel22)[:3000], "")],
        columns=["objective", "model", "decision", "evidence"])
    sheets = {
        "1 Model Inventory": inv,
        "2 Original Model Comparison": oc,
        "3 Individual Model Results": val.merge(tb[["model_id", "WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias"]], on="model_id", how="outer", suffixes=("_val_fold3", "_testB_reused")),
        "4 Phase 19": pd.read_csv(OUT / "p19/test_summary.csv"),
        "5 Phase 20": pd.read_csv(OUT / "p20/multilevel_summary.csv"),
        "6 Phase 21": pd.read_csv(OUT / "p21/test_summary.csv"),
        "7 Phase 22": pd.read_csv(OUT / "p22/report/models_mean.csv"),
        "8 Phase 23": pd.read_csv(OUT / "p23/validation_comparison_final.csv"),
        "9 Store x Category Results": pd.read_csv(T / "ranking_store_category_weekly_validation.csv"),
        "10 Fold-wise Comparison": pd.read_csv(T / "phase23_foldwise_store_category.csv"),
        "11 Forecast Horizon": hv.merge(ht.drop(columns=["label"]), on="model_id", how="outer"),
        "12 CM Counts": pd.concat(counts), "13 CM Normalized": pd.concat(rown + coln, keys=None),
        "14 Classification Metrics": cms,
        "15 Metrics Definitions": DEFS,
        "16 Data Quality Summary": pd.read_csv(OUT / "p22/report/data_quality_facts.csv"),
        "17 Final Model Selection": final,
        "Phase19 validation selection": pd.read_csv(OUT / "p19/validation_selection.csv"),
        "Phase21 validation M2": pd.read_csv(OUT / "p21/report_validation_m2.csv"),
        "Phase21 reconciliation": pd.read_csv(OUT / "p21/report_validation_reconciliation.csv"),
        "Phase22 selection rule": pd.read_csv(OUT / "p22/report/selection_rule.csv"),
        "Phase22 features": pd.read_csv(OUT / "p22/report/features_summary.csv"),
        "Phase23 selection rule": pd.read_csv(OUT / "p23/selection_rule_check.csv"),
        "Best model per level": pd.read_csv(T / "best_model_per_level.csv"),
        "Multilevel ranking (test B)": pd.read_csv(T / "ranking_multilevel_testB_previously_reused.csv"),
    }
    write(I / "Final_Model_Results.xlsx", sheets)
    write(I / "Individual_Model_Results.xlsx", {
        "Inventory": inv, "Validation fold3 (mean seeds)": val, "Validation fold3 by seed": vs, "Test B (previously reused)": tb,
        "Validation WAPE by horizon": hv, "Test B WAPE by horizon": ht, "Definitions": DEFS})
    th = json.load(open(CMO / "thresholds.json"))
    write(I / "Confusion_Matrix_Results.xlsx", {
        "Thresholds": pd.DataFrame([{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in th.items()}]),
        "Summary": cms, "Per class": pd.read_csv(CMO / "classification_metrics_per_class.csv"),
        "Counts": pd.concat(counts), "Row normalised": pd.concat(rown), "Column normalised": pd.concat(coln),
        "Note": pd.DataFrame({"note": ["Supplementary demand-band classification of regression forecasts; not forecasting accuracy.",
                                       "Rows: fold-3 validation (origins 113-124, targets 114-125), common to all 15 models; seed 42 forecast files.",
                                       "ENS21-REC and M4-REC have no validation forecasts -> not evaluated. Test weeks not used."]})})
    csvd = I / "Final_Results_CSV"; csvd.mkdir(exist_ok=True)
    for name, df in sheets.items():
        df.to_csv(csvd / (name.replace(" ", "_").replace("/", "-") + ".csv"), index=False)
    print("ok", len(sheets))


if __name__ == "__main__":
    main()
