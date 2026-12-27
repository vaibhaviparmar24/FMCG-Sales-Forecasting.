"""One executed notebook per genuinely evaluated model (17), built from saved forecasts and result tables only.
Run: python -m src.final.make_model_notebooks <out_dir>"""
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

from src.final.model_tables import INVENTORY
from src.final.model_text import DESC
from src.models import common as cm

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def build(mid, name, fam, phase, typ, status, reason, k):
    d = DESC[mid]
    C = [md(f"""# Model {k:02d}: {mid} - {name}
**Type:** {typ}. **Family:** {fam}. **Phase:** {phase}. **Final status:** {status}. {reason}

- **Architecture / how it works:** {d['arch']}
- **Inputs:** {d['inputs']}
- **Training and validation setup:** {d['setup']}
- **Strengths:** {d['strengths']}
- **Weaknesses:** {d['weaknesses']}

This notebook **does not retrain** the model. It loads the model's saved forecasts and recomputes its metrics live. Evidence types:
- **Validation fold 3:** origins 113–124, targets 114–125, the same 108,371 rows for every model.
- **Test set B:** scored in Phases 15–21 and reused, so it is documentation only, not independent evidence. Test weeks are not scored here.
- 100 − WAPE is not used as accuracy."""),
         code("""import os, sys
from pathlib import Path
ROOT = Path.cwd()
while not (ROOT / "configs" / "config.yaml").exists():
    ROOT = ROOT.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display
from src.p22 import common as c22
I = ROOT / "integration_final"; T = I / "tables"
MID = %r""" % mid)]
    vf = sorted((cm.ROOT / "integration_final/Individual_Model_Outputs/validation_forecasts_fold3").glob(f"{mid}_fold3_validation_seed*.csv"))
    if vf:
        C += [md("## Saved validation forecasts and live metrics (fold 3)"),
              code(f"""d = pd.read_csv(I / "Individual_Model_Outputs/validation_forecasts_fold3/{vf[0].name}")
display(d.head())
m = c22.metrics(d.rename(columns={{"actual": "y", "forecast": "yhat"}}))
display(pd.DataFrame([m]).round(4))
saved = pd.read_csv(T / "validation_fold3_metrics_by_seed.csv").query("model_id == @MID")
print("saved metrics (all seeds):"); display(saved[["seed", "WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias"]].round(4))"""),
              md("## Horizon-wise WAPE and actual vs forecast"),
              code("""hz = d.groupby("h").apply(lambda g: (g.forecast - g.actual).abs().sum() / g.actual.sum(), include_groups=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.3))
ax[0].bar(hz.index, hz.values); ax[0].set_ylim(0.3, max(0.7, hz.max() + 0.02)); ax[0].set_title("Validation WAPE by horizon"); ax[0].set_xlabel("weeks ahead")
g = d[d.h == 1].groupby("target_week")[["actual", "forecast"]].sum()
ax[1].plot(g.index, g.actual, "o-", label="actual"); ax[1].plot(g.index, g.forecast, "s--", label="forecast"); ax[1].legend(); ax[1].set_title("All series, h = 1 (validation weeks)")
plt.tight_layout(); plt.show()""")]
    C += [md("## Test set B (previously reused; read from saved results, not re-scored)"),
          code("""t = pd.read_csv(T / "test_setB_metrics_previously_reused.csv").query("model_id == @MID")
display(t.round(4) if len(t) else "no test-set-B result for this model (validation-only model, Phases 22-23)")"""),
          md("## Saved figure"),
          code(f"""for p in sorted((I / "Individual_Model_Outputs/graphs").glob(MID + "_*.png")):
    display(Image(filename=str(p), width=950))""")]
    return nbf.v4.new_notebook(cells=C, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for k, row in enumerate(INVENTORY, 1):
        nb = build(*row, k)
        NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(cm.ROOT / "notebooks")}}).execute()
        err = sum(any(o.get("output_type") == "error" for o in c.get("outputs", [])) for c in nb.cells if c.cell_type == "code")
        p = out / f"Model_{k:02d}_{row[0]}.ipynb"
        nbf.write(nb, p)
        print(p.name, "error cells:", err, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
