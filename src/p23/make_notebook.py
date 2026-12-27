"""Builds and executes notebooks/Phase23_Store_Category_Targeted.ipynb. Run: python -m src.p23.make_notebook"""
import nbformat as nbf
from nbclient import NotebookClient

from src.utils.config import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Phase 23 (D35) - targeted store x category weekly experiments (validation only)\nPlan: `reports/16_Phase23_D35_Plan.md`; "
       "report: `reports/17_Phase23_Results_Report.md`. No model is trained; test weeks 126-156 are blocked in code."),
    code("""import os, sys, json
from pathlib import Path
ROOT = Path.cwd()
while not (ROOT / "configs" / "config.yaml").exists():
    ROOT = ROOT.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
from src.models import common as cm
from src.p23 import experiments as X
print(cm.verify_approved()); R = X.P / "report\""""),
    md("## Final comparison (fold-wise and pooled folds 2-3)"),
    code("""display(pd.read_csv(R / "wape_foldwise.csv")); display(pd.read_csv(R / "overall.csv")); display(pd.read_csv(R / "fold3.csv"))"""),
    md("## Selection rule and per-seed confidence intervals"),
    code("""display(pd.read_csv(R / "selection_rule.csv")); display(pd.read_csv(R / "by_seed_ci.csv"))"""),
    md("## A. Low-volume diagnosis, B. sensitivity of the C4a factors"),
    code("""display(pd.read_csv(R / "low_volume.csv")); display(pd.read_csv(R / "sensitivity.csv"))"""),
    md("## C. Residual persistence, D. weights"),
    code("""log = [json.loads(l) for l in open(X.P / "experiment_log.jsonl")]
print(json.dumps(next(r for r in log if r["step"] == "residual_persistence")["by_seed"]["42"], indent=1))
print(json.dumps(json.load(open(X.P / "fitted_parameters.json"))["seed42_fold3"], indent=1))"""),
    md("## Live recomputation (seed 42) and frozen selection"),
    code("""J = X.load(42)
for ef in (2, 3):
    ev, out, _ = X.candidates(J, ef)
    print("fold", ef, {k: round(X.wape(v, ev.y), 5) for k, v in out.items()})
saved = pd.read_csv(X.P / "validation_comparison_by_seed.csv").query("seed == 42 and fold == 3 and candidate == 'REF_C4a'").WAPE.iloc[0]
ev, out, _ = X.candidates(J, 3); print("C4a fold 3 live - saved:", X.wape(out["REF_C4a"], ev.y) - saved)
print(open(X.P / "selection_p23.json").read())"""),
    code("""display(pd.read_csv(X.P / "checks.csv")); print(cm.verify_approved())"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
out = ROOT / "notebooks/Phase23_Store_Category_Targeted.ipynb"
nbf.write(nb, out)
err = [c for c in nb.cells if c.cell_type == "code" and any(o.get("output_type") == "error" for o in c.get("outputs", []))]
print("executed:", out, "error cells:", len(err))
