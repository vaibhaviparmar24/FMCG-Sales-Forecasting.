"""Builds and executes notebooks/Phase21_Median_Loss_and_Reconciliation.ipynb (reads saved P21 outputs, recomputes the
test metrics live from the saved forecasts and checks them against outputs/p21/test_summary.csv). Trains nothing."""
import nbformat as nbf
from nbclient import NotebookClient

from src.utils.config import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Phase 21 (deviation D33) - median-loss LightGBM, rebuilt ensemble and hierarchical reconciliation\n"
       "Separate, labelled experiment. Plan and decision rules: `reports/12_Phase21_D33_Plan.md` (incl. amendment D33-A1). "
       "All choices were made on fold-3 validation data and frozen in `outputs/p21/selection_p21.json` before the test set was "
       "scored once. Re-run: `bash scripts/queue9_p21_validation.sh`, then `recon-apply`, `evaluate`, `repro`. Phases 1-20 unchanged."),
    code("""import os, sys, json
from pathlib import Path
ROOT = Path.cwd()
while not (ROOT / "configs" / "config.yaml").exists():
    ROOT = ROOT.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
from src.models import common as cm
print(cm.verify_approved())
P = Path("outputs/p21")"""),
    md("## 1. Pre-implementation checks (ORDER_ITEM availability, loss of M3/M4)"),
    code("""import hashlib
h = hashlib.sha256(open("data/raw/ORDER_ITEM.csv", "rb").read()).hexdigest()
n = sum(1 for _ in open("data/raw/ORDER_ITEM.csv")) - 1
print("ORDER_ITEM rows:", n, "(spreadsheet row limit 1,048,575 -> truncated export); sha256:", h[:12], "...")
log = [json.loads(l) for l in open(P / "experiment_log.jsonl")]
print(json.dumps(next(r for r in log if r["step"] == "check_loss"), indent=1))"""),
    md("## 2. Validation: M2 with L1 (median) objective"),
    code("""display(pd.read_csv(P / "m2_l1_grid_validation.csv").round(4))
t = next(r for r in log if r["step"] == "tune_m2"); print({k: t[k] for k in ["selected_l1_config", "val_wape_M2_L1", "val_wape_references"]})"""),
    md("## 3. Validation: ensemble weights and split-half check"),
    code("""display(pd.read_csv(P / "ensemble21_validation.csv").round(4).T)"""),
    md("## 4. Validation: reconciliation (non-overlapping split, D33-A1)"),
    code("""R = pd.read_csv(P / "reconciliation_validation.csv"); display(R.round(4).T)
rs = [r for r in log if r["step"] == "recon_select"]
print("first (leaky, not used):", rs[0]["mean_bottom_wape_119_124_ENS21"])
print("corrected (used):      ", rs[-1]["mean_bottom_wape_119_124_ENS21"]); print(json.dumps(rs[-1]["diagnostics"], indent=1))"""),
    md("## 5. Frozen selection"),
    code("""print(open(P / "selection_p21.json").read()); print(open(P / "TEST_SCORED.lock").read())"""),
    md("## 6. Test set B (scored once) - recomputed live from the saved forecasts"),
    code("""from src.evaluation import metrics as ev
models = [("ENS21", "P21", cm.SEEDS), ("M4", "E1", cm.SEEDS), ("ENS_M4_M3_M2", "P19", cm.SEEDS), ("M2_L1", "P21", [42]),
          ("M2", "E1", [42]), ("ENS21_REC_WLS_var", "P21", cm.SEEDS), ("M4_REC_WLS_var", "P21", cm.SEEDS)]
live = []
for m, v, seeds in models:
    t = pd.concat([ev.all_metrics(m, s, v) for s in seeds]); t = t[t.view == "B"]
    live.append({"label": f"{m} ({v})", **t[["WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias"]].mean().to_dict()})
live = pd.DataFrame(live).set_index("label"); display(live.round(4))
saved = pd.read_csv(P / "test_summary.csv").set_index("label")
print("max |live - saved| WAPE:", float((live.WAPE - saved.WAPE.reindex(live.index)).abs().max()))"""),
    code("""I = pd.read_csv(P / "test_inference.csv")
display(I[["comparison", "seed_A", "WAPE_A", "WAPE_B", "delta", "ci_lo", "ci_hi", "p_boot_holm", "p_2way_holm", "grade_this_seed", "favoured"]].round(4))"""),
    code("""M = pd.read_csv(P / "test_multilevel_summary.csv"); display(M.pivot(index="label", columns="level", values="WAPE").round(4))"""),
    md("## 7. Integrity, leakage and reproducibility checks"),
    code("""display(pd.read_csv(P / "checks_post.csv"))
print(json.dumps(next(r for r in log if r["step"] == "repro"), indent=1))
print(cm.verify_approved())"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
out = ROOT / "notebooks/Phase21_Median_Loss_and_Reconciliation.ipynb"
nbf.write(nb, out)
err = [c for c in nb.cells if c.cell_type == "code" and any(o.get("output_type") == "error" for o in c.get("outputs", []))]
print("executed:", out, "error cells:", len(err))
