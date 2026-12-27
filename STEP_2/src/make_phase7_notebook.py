"""Builds and executes notebooks/Phase7_Store_Zero_Sales_Monitoring.ipynb.
Run from the project root:   python -m src.make_phase7_notebook
"""
import nbformat as nbf
from nbclient import NotebookClient

from src.utils.config import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Phase 7 — Store-wise Zero-Sales Monitoring
**Methodology:** frozen Phase 3 v5, Sections 6 and 7.4 · **Data:** provided FMCG transactional dataset (origin unverified)
**This is descriptive analysis. No forecasting or classification model is trained.**

**Inputs:** approved outputs only.
- `data/processed/store_week.parquet` (Phase 5)
- `data/processed/panel_store_product.parquet` (Phase 5)
- `data/features/K_store_holiday.parquet` (Phase 6)
- frozen thresholds in `configs/config.yaml`

**What we look for, store by store and week by week:**

| Category | Meaning |
|---|---|
| **A. No orders** | The store recorded no orders at all in the week, after its first order |
| **B. Orders but no observed item sales** | Orders exist, but none of them has item rows (ORDER_ITEM truncation), so sales cannot be observed |
| **C. Sudden decline** | Units below 50% of the trailing 8-week median **and** robust z below −3. A heuristic flag, calibrated by permutation |

Each alert gets an **evidence class**:
- *Possible explanation* if a check applies: holiday week, item coverage below 90%, or the ramp-up period.
- Otherwise *Insufficient evidence — cause unknown*.

There are no store-opening or inventory records, so **no alert can claim a closure or a stock-out.**

Terminal alternative: `python -m src.run_phase7`."""),
code("""import os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import pandas as pd
from IPython.display import Image, display
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 140)
from src.utils.config import load_config
cfg = load_config()
print("Frozen thresholds:", cfg["zero_sales_analysis"]["store_drop"], "| permutation copies:",
      cfg["zero_sales_analysis"]["permutation_copies"], "| seed:", cfg["training"]["seeds"][0])"""),
md("""## Step 1 — Store-week metrics, alerts and permutation calibration
For every store-week, `src/analysis/store_monitoring.py` computes:
- units and orders;
- the share of the 200 products with zero sales (probable zeros only; missing cells are excluded);
- the store's share of chain units;
- the run of consecutive no-order weeks;
- the sudden-drop flag, with its trailing median and robust z;
- the year-on-year ratio;
- the activity status.

**Operational details fixed before any result was produced** (logged as D15):
- The trailing window is the 8 weeks before t, inside the store's active period.
- A zero MAD gives no flag.
- Permutation shuffles a store's weeks as whole rows, using 20 copies and seed 42.
- "Clearly above chance" means the observed count exceeds **all** 20 permuted counts."""),
code("""from src.analysis import store_monitoring as sm
R = sm.run(cfg, verbose=False)
m, alerts = R["metrics"], R["alerts"]
print("Store-weeks:", len(m), "| activity status:", m.activity_status.value_counts().to_dict())
display(R["counts"])"""),
md("### Store-week metrics (first rows of one store)"),
code("""display(m[m.store_id == "ST0019"].head(12))"""),
md("### Category A — store-weeks with no orders"),
code("""A = alerts[alerts.alert_category.str.startswith("A")]
print(len(A), "store-weeks in", A.store_id.nunique(), "stores; weeks", A.week.min(), "-", A.week.max(),
      f"({A.week_start.min()} to {A.week_start.max()}); split:", A.split.value_counts().to_dict())
print("Longest run of consecutive no-order weeks:", int(m.consec_no_order_weeks.max()))
display(A[["store_id", "week", "week_start", "observation", "evidence_class", "possible_explanation"]].head(10))"""),
md("### Category B — orders recorded but no observed item sales"),
code("""B = alerts[alerts.alert_category.str.startswith("B")]
print(len(B), "store-weeks in", B.store_id.nunique(), "stores")
display(B[["store_id", "week", "week_start", "observation", "supporting_evidence", "evidence_class"]])"""),
md("""In each of these weeks the store had exactly **one** order, and that order is among the item-less orders listed in Phase 5. Sales are **unobservable**, not zero."""),
md("### Category C — sudden declines (heuristic flags)"),
code("""C = alerts[alerts.alert_category.str.startswith("C")]
print(len(C), "flags in", C.store_id.nunique(), "stores | split:", C.split.value_counts().to_dict(),
      "| ramp-up:", int((C.week <= 45).sum()), "post-ramp:", int((C.week > 45).sum()))
print("Evidence:", C.evidence_class.value_counts().to_dict())
for k in ("holiday", "coverage", "ramp-up"):
    print(f"  evidence mentions {k}:", int(C.possible_explanation.fillna('').str.contains(k).sum()))
print("Flags whose units are a lower bound (k >= 1):", int(C.units_lower_bound_flag.sum()))
display(C[["store_id", "week", "week_start", "split", "observation", "evidence_class", "possible_explanation"]].head(12))
display(Image(filename=str(ROOT / "outputs/store_analysis/example_store_flags.png")))"""),
md("""## Permutation calibration (methodology 7.4)
The sudden-drop flag is recomputed on 20 copies of each store's series with the weeks shuffled. That gives the number of flags expected when timing carries no information."""),
code("""display(pd.DataFrame([R["calibration"]]).T.rename(columns={0: "frozen calibration"}))
display(pd.DataFrame([R["supplementary"]]).T.rename(columns={0: "supplementary (post-ramp only)"}))
display(Image(filename=str(ROOT / "outputs/store_analysis/permutation_calibration.png")))"""),
md("""**Reading the result:**
- The frozen decision: the observed count (161) is **not** above the permuted counts (771–868). The sudden-drop flag is therefore **not distinguishable from chance**, and per methodology 7.4 it will **not be used in the Phase 8 root-cause table**.
- The permuted null is large because shuffling mixes the low ramp-up weeks into the trailing window of later weeks. Permutation destroys trend, which is a stated limitation of 7.4.
- The supplementary post-ramp calibration removes most of that effect: 131 observed flags against a null mean of 131.0 (range 108–148). The flags occur at about the rate expected from normal week-to-week fluctuation.
- They are kept as **monitoring flags only**, with their evidence. None is a statistical finding."""),
md("## Charts"),
code("""for f in ["store_status_heatmap.png", "alerts_per_week.png", "zero_product_share.png"]:
    display(Image(filename=str(ROOT / "outputs/store_analysis" / f)))"""),
md("""## Step 2 — Independent validation
Each quantity is recomputed by a **different** code path:
- units from the store × product panel, and orders from `orders.parquet`;
- the sudden-drop flag with a vectorised pandas method, and the run lengths with cumulative sums.

The checks also confirm that:
- shares sum to 100%;
- the alert set is exactly the A/B/C weeks;
- the wording contains no closure or stock-out claim;
- the permutation is reproducible."""),
code("""from src.analysis import validate_store_monitoring as vsm
v = vsm.run(cfg, verbose=False)
display(v)
print("PASS:", (v.status == "PASS").sum(), "FAIL:", (v.status == "FAIL").sum())"""),
md("## Per-store summary"),
code("""s = pd.read_csv(ROOT / "outputs/store_analysis/store_summary.csv")
display(s.sort_values("alerts_total", ascending=False).head(10))
display(s.describe().T[["mean", "min", "max"]].round(2))"""),
md("""## Step 3 — Output completion (packaging only)
`src/analysis/phase7_outputs.py` reads the existing Phase 7 outputs and writes the summary tables, three extra figures (in `outputs/store_analysis/figures/`), the validation report and the findings text. **It recomputes no flag, alert or calibration result**, and cross-checks every total against the source files."""),
code("""from src.analysis import phase7_outputs
P = phase7_outputs.build(cfg, verbose=False)
display(P["checks"])
display(P["interruption"].drop(columns="note"))
display(P["zero"].drop(columns="note"))
display(P["sudden"])
for f in ["weekly_total_sales_trend.png", "no_orders_vs_no_observed_items.png", "interruption_duration_distribution.png"]:
    display(Image(filename=str(ROOT / "outputs/store_analysis/figures" / f)))
print((ROOT / "outputs/store_analysis/phase7_findings_summary.txt").read_text())"""),
md("""## Limitations
- **No store-opening or inventory data.** "No orders" or "no observed sales" can never be called a closure or a stock-out. The cause stays *unknown* unless an evidence check applies, and even then it is only a *possible explanation*.
- **Item truncation:** 100 of the 161 sudden-drop flags fall in weeks whose units are lower bounds (k ≥ 1 item-less orders).
- **Calibration is timing-free:** permutation destroys trend and seasonality, so it calibrates timing-free false alerts only. The supplementary post-ramp calibration is for interpretation only, not the frozen decision.
- **Pre-specified details:** the operational details in D15 (window, MAD = 0, the "clearly above" rule) were fixed before any result was produced.

**No model was trained in Phase 7.**"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "fmcg", "display_name": "FMCG Forecasting (.venv)", "language": "python"}})
NotebookClient(nb, timeout=1800, kernel_name="fmcg", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, ROOT / "notebooks" / "Phase7_Store_Zero_Sales_Monitoring.ipynb")
print("Executed and saved: notebooks/Phase7_Store_Zero_Sales_Monitoring.ipynb")
