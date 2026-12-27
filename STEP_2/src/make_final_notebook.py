"""Builds and executes the final project notebook (deliverable 2) and the Phase 9-15 notebook.

  deliverables/FMCG_Sales_Forecasting_Complete_Notebook.ipynb  (copy also in notebooks/)
  notebooks/Phase9_15_Modelling_and_Evaluation.ipynb

The notebook verifies all approved checksums, walks through every phase, RE-RUNS the fast steps live (M1 seasonal
naive, M2 LightGBM final fit, the full metric computation and the statistical inference from the saved forecasts)
and loads the saved outputs of the long deep-learning runs (their exact commands are printed; set RUN_DEEP=True to
retrain them, which takes hours on 2 CPU cores). Run: python -m src.make_final_notebook
"""
import shutil

import nbformat as nbf
from nbclient import NotebookClient

from src.utils.config import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

SETUP = code("""import os, sys, json, warnings, glob
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd()
while not (ROOT / "configs" / "config.yaml").exists():
    ROOT = ROOT.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from IPython.display import Image, display, Markdown
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 120)
from src.models import common as cm
RUN_DEEP = False      # True = retrain M3-M7 (hours on 2 CPU cores); False = load the saved executed outputs
print(cm.verify_approved())""")

PHASES_1_8 = [
    md("""## Phases 1-8 (approved and locked)
| Phase | Result | Evidence |
|---|---|---|
| 1 Base paper | STL-DCSInformer-ETS (Ma, He & Zheng, 2025) analysed | `docs/base_paper/` |
| 2 Audit | 14 raw CSVs; ORDER_ITEM truncated at 1,048,575 rows (6.36% of orders without items) | `reports/01_Dataset_Audit_Report.md` |
| 3 Methodology | v5 frozen | `docs/Methodology_v5_FROZEN.md` + SHA-256 |
| 4 Environment | verified | `reports/03_Phase4_Environment_Report.md` |
| 5 Preprocessing | weekly panels, zero/missing classes (Jeffreys rule) | `reports/04_Phase5_Preprocessing_Report.md` |
| 6 Features | 54 leakage-safe inputs, 30/30 leakage checks | `reports/05_Phase6_Feature_Engineering_Report.md` |
| 7 Store monitoring | 260 alerts; sudden-drop flag not distinguishable from chance | `reports/06_Phase7_Store_Zero_Sales_Report.md` |
| 8 Product root cause | 0 root-cause findings (D22); 197/200 products decline chain-wide | `reports/07_Phase8_Product_Root_Cause_Report.md` |"""),
    code("""p = pd.read_parquet("data/processed/panel_store_category.parquet")
print("store x category panel:", p.shape, "| series:", p.groupby(["store_id","category_id"]).ngroups)
display(p.zclass_label.value_counts().to_frame("cells"))
display(pd.read_csv("outputs/preprocessing/class_counts.csv").head(10))
print(open("outputs/product_analysis/phase8_findings_summary.txt").read()[:2500])"""),
]

PH9_15 = [
    md("""## Phase 9 - cost benchmark (D12) and LSSG cache
Measured on this machine and the pre-registered rules of methodology 11.3 applied (D24)."""),
    code("""display(pd.read_csv("outputs/benchmark/costs.csv").round(4))
print(json.dumps(json.load(open("outputs/benchmark/decisions.json")), indent=1))
runs = [json.loads(l) for l in open("outputs/logs/runs.jsonl")]
print([r for r in runs if r["run"].startswith("LSSG")])"""),
    md("""## Phase 13 input - seasonal period eligibility (5.2)
No candidate period passed conditions (a)+(b) for any category or fit window, so M6 is "M6 (no eligible seasonality)" (D25)."""),
    code("""e = pd.read_csv("outputs/models/seasonality_eligibility_store_category_start1.csv")
display(e[e.F_S.notna()].groupby(["fit_end","m"]).agg(F_S_max=("F_S","max"), acf_max=("acf_m","max"),
        acf_limit=("acf_limit","first"), passed_b=("b_evidence","sum")).round(3))"""),
    md("""## Phase 10 - M1 seasonal naive and M2 LightGBM (re-run live)"""),
    code("""from src.models import m1_seasonal_naive, m2_lightgbm
F1, fb = m1_seasonal_naive.run(); print("M1 fallbacks:", fb)
model2, F2, info2, X, cols = m2_lightgbm.run(verbose=False); print("M2:", info2)"""),
    md("""## Phases 9, 11-14 - deep models (M5, M3, M4, M6, M7)
Exact commands (run by `scripts/queue*.sh`; checkpoints in `models/`). Training logs below are the executed runs."""),
    code("""cmds = ["python -m src.models.decomp_deep --model M5 --seed S", "python -m src.models.plain_deep --model M3 --seed S",
        "python -m src.models.plain_deep --model M4 --seed S", "python -m src.models.plain_deep --model M6 --seed S",
        "python -m src.models.m7_residual --seed S"]
print("\\n".join(cmds))
if RUN_DEEP:
    import subprocess
    for c in cmds: subprocess.run(c.replace("S", "42"), shell=True, check=True)
t = pd.read_csv("outputs/metrics/timing.csv")
display(t.dropna(subset=["total_seconds"]).round(2))"""),
    code("""rr = [r for r in runs if r["run"].startswith("M7/store_category/E1")]
display(pd.DataFrame(rr)[["run","retention_fold3_wape_M6","retention_fold3_wape_M7","relative_gain","retained"]])
print(json.load(open("outputs/models/M5_rf_rfe_selected_store_category.json"))["selected"])"""),
    md("""## Phase 15 - evaluation (recomputed live from the saved forecasts)"""),
    code("""from src.run_phase15_evaluation import metric_table, summarise, available
T = metric_table(); S = summarise(T)
print("forecast files:", available())
display(S[S.view == "B"].sort_values("WAPE_mean")[["model","n_seeds","WAPE_mean","WAPE_sd","MAE_mean","RMSE_mean","MASE_mean","Bias_mean"]].round(4))
display(S[S.view == "fixed_origin_125"].sort_values("WAPE_mean")[["model","WAPE_mean","MAE_mean","Bias_mean"]].round(4))"""),
    code("""from src.run_phase15_evaluation import inference_e1
R = inference_e1()
display(R[["seed_A","A","B","WAPE_A","WAPE_B","delta","ci_lo","ci_hi","p_boot_holm","p_2way_holm","reliability_ratio",
           "dm_p","win_rate_origins","grade_this_seed","grade_final_all_seeds"]].round(4))"""),
    code("""display(pd.read_csv("outputs/metrics/ablations.csv").round(4))
p = Path("outputs/metrics/s1_s3_metrics.csv")
if p.exists():
    s = pd.read_csv(p); display(s[s.view == "B"][["model","seed","variant","level","WAPE","MAE","Bias"]].round(4))
display(pd.read_csv("outputs/metrics/truncation_bias.csv").round(4))
print(json.load(open("outputs/metrics/context.json")))"""),
    code("""for f in ["e1_wape_by_horizon.png", "e1_actual_vs_forecast.png", "e1_residuals.png"]:
    display(Image(filename=f"outputs/figures/{f}"))
for f in ["M2_shap_summary.png", "M7_corrector_shap_summary.png"]:
    if Path(f"outputs/explainability/{f}").exists(): display(Image(filename=f"outputs/explainability/{f}"))
w = Path("outputs/explainability/M6_TFT_variable_selection_weights.csv")
if w.exists(): display(pd.read_csv(w).groupby("block").head(8))"""),
]

P19 = [
    md("""## Phase 19 (deviation D31) - validation-only tuning and M4 + M3 + M2 ensemble (separate, labelled experiment)
All choices (learning rates for M3/M6, LightGBM grid, ensemble weights) were made on fold-3 validation forecasts and frozen in
`outputs/p19/selection.json` before the test set was scored once. E1 results above are unchanged. Re-run everything with
`bash scripts/queue8_p19.sh`. No accuracy = 100 - WAPE is reported."""),
    code("""sel = json.load(open("outputs/p19/selection.json")); print("frozen before test scoring:", sel["frozen_before_test_scoring"])
display(pd.read_csv("outputs/p19/validation_selection.csv").round(4))
display(pd.read_csv("outputs/p19/ensemble_weights.csv").round(4))"""),
    code("""# test metrics recomputed live from the saved P19 / E1 forecasts (check against outputs/p19/test_summary.csv)
from src.evaluation import metrics as ev
chk = []
for m, var in [("M4", "E1"), ("ENS_M4_M3_M2", "P19"), ("ENS_equal_reference", "P19"), ("M3", "P19"), ("M3", "E1"), ("M2", "P19"), ("M2", "E1")]:
    seeds = [42] if m == "M2" else [42, 123, 2025]
    t = pd.concat([ev.all_metrics(m, s, var) for s in seeds]); t = t[t.view == "B"]
    chk.append({"model": f"{m} ({'P19 tuned' if var == 'P19' else 'E1 original'})", **t[["WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias"]].mean().to_dict()})
live = pd.DataFrame(chk).sort_values("WAPE"); display(live.round(4))
saved = pd.read_csv("outputs/p19/test_summary.csv").set_index("label")
print("max |live - saved| WAPE:", float((live.set_index("model").WAPE - saved.WAPE.reindex(live.model).to_numpy()).abs().max()))"""),
    code("""display(pd.read_csv("outputs/p19/ensemble_inference_summary.csv").round(4))
display(pd.read_csv("outputs/p19/tuned_vs_original_inference.csv")[["A", "seed_A", "WAPE_A", "WAPE_B", "delta", "ci_lo", "ci_hi", "p_boot_holm", "p_2way_holm", "grade_this_seed"]].round(4))
display(Image(filename="outputs/figures/p19_test_wape.png"))"""),
]

END = [
    md("""## Phases 16-18
- **Dashboard:** `streamlit run dashboard/app.py` (reads saved outputs only).
- **Report:** `deliverables/FMCG_Sales_Forecasting_Thesis_and_Viva_Guide.pdf`.
- **Package:** `deliverables/FMCG_Sales_Forecasting_Complete_Project.zip`."""),
    code("""print(cm.verify_approved())"""),
]


def build(path, cells, title):
    nb = nbf.v4.new_notebook(cells=[md(title), SETUP] + cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
    NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbf.write(nb, path)
    print("executed:", path)


if __name__ == "__main__":
    build(ROOT / "notebooks/Phase9_15_Modelling_and_Evaluation.ipynb", PH9_15,
          "# Phases 9-15 - Modelling and evaluation\nFrozen methodology v5 with D12-D26. Provided FMCG transactional dataset (origin unverified).")
    title = ("# FMCG Sales Forecasting Using an Advanced Hybrid Decomposition, Deep Learning and Machine Learning Approach\n"
             "**Complete project notebook (Phases 1-18, plus the separately labelled Phase 19 / D31 experiment).** Data: provided FMCG transactional dataset (origin unverified). "
             "Base paper: Ma, He & Zheng (2025), STL-DCSInformer-ETS, Applied Sciences 15, 1516.")
    p = ROOT / "deliverables/FMCG_Sales_Forecasting_Complete_Notebook.ipynb"
    build(p, PHASES_1_8 + PH9_15 + P19 + END, title)
    shutil.copy(p, ROOT / "notebooks/FMCG_Sales_Forecasting_Complete_Notebook.ipynb")
