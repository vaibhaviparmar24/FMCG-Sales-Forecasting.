"""Builds and executes notebooks/Phase22_Store_Category_Improvement.ipynb (recomputes key validation results live from
saved validation forecasts; reads no test actuals). Run: python -m src.p22.make_notebook"""
import nbformat as nbf
from nbclient import NotebookClient

from src.utils.config import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Phase 22 (D34) - store x category weekly forecasting: diagnosis, data quality, validation-only experiments\n"
       "Plan: `reports/14_Phase22_D34_Plan.md`; results: `reports/15_Phase22_Results_Report.md`. The final test weeks (126-156) "
       "are not read anywhere in this notebook (guarded in `src/p22/common.py::truth`)."),
    code("""import os, sys, json
from pathlib import Path
ROOT = Path.cwd()
while not (ROOT / "configs" / "config.yaml").exists():
    ROOT = ROOT.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
from src.models import common as cm
from src.p22 import common as c22
print(cm.verify_approved()); P = c22.P; R = P / "report\""""),
    md("## Step 1 - ENS21 error diagnosis (fold-3 validation)"),
    code("""for t in ["diag_overall", "diag_categories", "diag_horizon", "diag_volume", "diag_demand_class", "diag_zero_share", "diag_concentration", "diag_correlates"]:
    print("##", t); display(pd.read_csv(R / f"{t}.csv"))
display(pd.read_csv(R / "diag_stores_top15.csv"))"""),
    code("""# live recomputation of the ENS21 fold-3 validation WAPE (mean over seeds)
F = pd.concat([c22.attach(c22.fold_frame(pd.read_parquet(c22.FC / "P21_validation" / f"ENS21__seed{s}.parquet"), 3)) for s in cm.SEEDS])
live = c22.metrics(F)["WAPE"]; saved = pd.read_csv(P / "diagnosis/overall.csv").query("seed == 'mean'").WAPE.iloc[0]
print("live", live, "saved", saved, "diff", abs(live - saved))"""),
    md("## Step 2 - data-quality investigation"),
    code("""display(pd.read_csv(R / "data_quality_facts.csv"))"""),
    md("## Step 3 - feature experiments"),
    code("""display(pd.read_csv(P / "features/feature_leakage_test.csv")); display(pd.read_csv(R / "features_summary.csv"))"""),
    md("## Steps 4-6 - model experiments, selection rule, side effects"),
    code("""display(pd.read_csv(R / "models_mean.csv")); display(pd.read_csv(R / "selection_rule.csv"))
for t in ["subgroup_volume_tercile", "subgroup_hgroup", "subgroup_category_id", "aggregate_side_effects"]:
    display(pd.read_csv(R / f"{t}.csv"))"""),
    code("""# live recomputation of C0 vs C4a on fold 3 (parameters fitted on folds 1-2), seed 42
from src.p22.model_experiments import load, candidates, wape
J = load(42); ev, res, prm = candidates(J, 3)
print({k: round(wape(v, ev.y), 5) for k, v in res.items()}); print(prm["C0"], prm["C4a_volume_group_scaling"])"""),
    code("""print(open(P / "selection_p22.json").read())"""),
    md("## Step 7 - checks"),
    code("""display(pd.read_csv(P / "checks.csv")); print(cm.verify_approved())"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
out = ROOT / "notebooks/Phase22_Store_Category_Improvement.ipynb"
nbf.write(nb, out)
err = [c for c in nb.cells if c.cell_type == "code" and any(o.get("output_type") == "error" for o in c.get("outputs", []))]
print("executed:", out, "error cells:", len(err))
