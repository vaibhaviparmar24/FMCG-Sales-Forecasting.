"""Builds and executes notebooks/Phase5_Data_Preprocessing.ipynb (code + explanations + outputs).

Run from the project root:   python -m src.make_phase5_notebook
"""
import nbformat as nbf
from nbclient import NotebookClient

from src.utils.config import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Phase 5 — Data Cleaning and Preprocessing
**Project:** FMCG Sales Forecasting Using an Advanced Hybrid Decomposition, Deep Learning and Machine Learning Approach
**Data:** provided FMCG transactional dataset (origin unverified) · **Methodology:** frozen Phase 3 v5 (`docs/Methodology_v5_FROZEN.md`)

This notebook runs the complete Phase 5 pipeline and shows its actual outputs. **No model is trained.**

| Step | What happens | Code |
|---|---|---|
| 1 | Load and validate the 14 raw CSV files | `src/data/load_validate.py` |
| 2 | Build cleaned tables and weekly panels; classify zero and missing cells | `src/data/build_panels.py` |
| 3 | Validate the panels; class counts, sensitivity tables, truncation coverage | `src/data/validate_panels.py` |
| 4 | Apply and check the frozen 80:20 chronological split | (inside steps 2–3) |

**How to run:** open this notebook from the project folder with the kernel *FMCG Forecasting (.venv)* and choose *Run All*. The same pipeline also runs from a terminal with `python -m src.run_phase5`."""),
code("""# Setup: make the project importable and show the frozen calendar
import os, sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import pandas as pd
from IPython.display import Image, display
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
from src.utils.config import load_config, week_start
cfg = load_config()
cal = cfg["calendar"]
print("Project root:", ROOT)
print("Training weeks", cal["train_weeks"], "=", week_start(1).date(), "to", week_start(125).date())
print("Test weeks    ", cal["test_weeks"], "=", week_start(126).date(), "to", week_start(156).date())"""),
md("""## Step 1 — Load and validate the 14 raw files
The loader reads each CSV with an **explicit schema**: exact column names and types, and dates parsed with their exact format (`ORDER.order_date` is DD-MM-YYYY, all other dates are YYYY-MM-DD). It then checks:
- the files are present and unchanged (SHA-256);
- columns, types, missing values and duplicate keys;
- all 13 foreign-key relationships;
- basic value ranges.

The raw files are read-only and are never modified."""),
code("""from src.data.load_validate import validate_all
tables, raw_checks, raw_summary = validate_all(cfg, verbose=False)
print(f"Raw checks: {(raw_checks.status=='PASS').sum()} passed, {(raw_checks.status=='FAIL').sum()} failed")
display(raw_summary)
display(raw_checks[raw_checks.section.isin(["files", "relations", "values"])])"""),
md("""## Step 2 — Cleaned tables and weekly panels
**Weeks** run Sunday to Saturday; week 1 starts 2023-02-26 and week 156 starts 2026-02-15.

**Target `y_obs`** = units sold in **item-observed orders**. The 22,671 orders that have no item rows (ORDER_ITEM truncation) are listed separately and are **never counted as zero sales**.

**Activity:** a store's series starts at its first recorded order. Earlier weeks are *pre-activity* and get no row.

**Zero / missing classes** (frozen methodology 3.5), for a zero cell where the store had orders:

| Class | Rule | Target `y` |
|---|---|---|
| `observed` | y > 0, no item-less orders (k = 0) | y |
| `observed_lower_bound` | y > 0, k ≥ 1 item-less orders | y (lower bound, flagged) |
| `probable_zero` | y = 0 and (k = 0 or P_absent_L ≥ 0.80) | 0 |
| `uncertain_zero_missing_items` | y = 0, k ≥ 1, P_absent_L < 0.80 | **missing (NaN)** |
| `insufficient_support_zero` | y = 0, store has < 100 item-observed training orders | **missing (NaN)** |
| `possible_interruption_unknown_cause` | store had no orders at all that week | 0, flagged |

Here P_absent_L = (1 − q^U)^k, and q^U is the Jeffreys 97.5% upper bound of the share of the store's item-observed **training** orders that contain the category (or product)."""),
code("""from src.data.build_panels import build_panels
panels = build_panels(cfg)
sc = panels["store_category"]
print("\\nPrimary panel (store x category x week):")
display(sc.head(8))
print(json.dumps(json.loads((ROOT / "data/processed/panel_manifest.json").read_text()), indent=1))"""),
md("""## Step 3 — Validation checks (methodology 3.5)
Each check is recomputed **independently**, from the raw CSVs or with separate code:
1. the grids reconcile;
2. there are no pre-activity rows;
3. unit totals equal a raw join;
4. interruption weeks have no orders;
5. every zero class matches an independent recomputation of the Jeffreys rule;
6. 20 random cells match the raw files.

The split checks follow."""),
code("""from src.data import validate_panels as vp
checks = vp.run_checks(cfg, verbose=False)
display(checks)
display(pd.read_csv(ROOT / "outputs/preprocessing/spot_check_20_cells.csv"))"""),
md("## Exact class counts by split"),
code("""cc = vp.class_counts(cfg); vp.class_chart(cc, cfg)
display(cc)
display(Image(filename=str(ROOT / "outputs/preprocessing/class_counts.png")))"""),
md("""## Sensitivity tables
These count how many zero cells would be classed *uncertain* (treated as missing) under:
- thresholds 0.70, 0.80 and 0.90;
- the point estimate q̂ instead of the upper bound q^U;
- q estimated from the last 26 training weeks only.

**Only the frozen setting (q^U from the full training period, threshold 0.80) is used for modelling.** The others show how sensitive the classification is. The q-drift table compares q̂ in 2024 training weeks with q̂ in 2025 training weeks, as a stationarity check."""),
code("""sens = vp.sensitivity(cfg)
display(sens[sens.split == "all"].pivot_table(index=["level", "q_variant"], columns="threshold", values="uncertain_zero_missing_items"))
print("Frozen setting, by split:")
display(sens[sens.frozen_setting])
display(pd.read_csv(ROOT / "outputs/preprocessing/q_drift_2024_vs_2025.csv"))"""),
md("""## ORDER_ITEM truncation: affected orders and coverage
`item_coverage` = orders with item rows ÷ all orders, per store-week, computed from ORDER.csv (which is complete). It is used **only to interpret results**, never as a model input."""),
code("""cov = vp.coverage(cfg)
print(cov["summary"])
display(cov["coverage"])
display(cov["by_channel"])
display(pd.read_csv(ROOT / "data/interim/orders_missing_items.csv").head())
display(Image(filename=str(ROOT / "outputs/preprocessing/coverage_by_week.png")))"""),
md("""## Frozen 80:20 chronological split
Train = weeks 1–125, test = weeks 126–156; no shuffling. The validation folds (weeks 90–101, 102–113 and 114–125) lie inside the training period. The ramp-up flag marks weeks 1–45."""),
code("""rows = []
for name, df in [("store x category", sc), ("store x product", panels["store_product"]), ("product", panels["panel_product"])]:
    g = df.groupby("split").agg(rows=("week", "size"), first_week=("week", "min"), last_week=("week", "max"))
    g["pct_rows"] = (100 * g.rows / g.rows.sum()).round(2); g["level"] = name
    rows.append(g.reset_index())
split = pd.concat(rows)[["level", "split", "rows", "pct_rows", "first_week", "last_week"]]
split["first_date"] = split.first_week.map(lambda w: week_start(int(w)).date())
split["last_date"] = split.last_week.map(lambda w: week_start(int(w)).date())
display(split)
print("Validation-fold rows (store x category):", sc[sc.valid_fold > 0].groupby("valid_fold").week.agg(["min", "max", "size"]).to_dict("index"))
print("Ramp-up rows (store x category):", int(sc.ramp_up.sum()))"""),
md("## Secondary level: product eligibility (training data only)"),
code("""el = pd.read_csv(ROOT / "data/processed/product_eligibility.csv")
print("Eligible products:", int(el.eligible_secondary.sum()), "of", len(el))
display(el.describe().T[["min", "50%", "max"]])"""),
md("""## Outputs written by Phase 5

| Folder | Files |
|---|---|
| `data/interim/` | `orders.parquet`, `order_lines.parquet`, `orders_missing_items.csv`, `promotions.parquet`, `price_changes.parquet`, `external_weekly.parquet`, `sessions.parquet`, `campaign_touch.parquet`, `support_tickets.parquet`, `customers.parquet`, `dim_*.parquet` |
| `data/processed/` | `store_week.parquet`, **`panel_store_category.parquet` (primary)**, `panel_store_product.parquet`, `panel_product.parquet`, `product_eligibility.csv`, `q_estimates_*.parquet`, `panel_manifest.json` |
| `outputs/preprocessing/` | `raw_validation_checks.csv`, `raw_file_summary.csv`, `panel_validation_checks.csv`, `spot_check_20_cells.csv`, `class_counts.csv/.png`, `sensitivity_zero_classification.csv`, `q_drift_2024_vs_2025.csv`, `coverage_summary.csv`, `coverage_by_split_channel.csv`, `coverage_by_week.csv/.png`, `truncation_summary.json` |

**No model was trained in Phase 5.** Next is Phase 6: feature engineering and the leakage test."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "fmcg", "display_name": "FMCG Forecasting (.venv)", "language": "python"}})
path = ROOT / "notebooks" / "Phase5_Data_Preprocessing.ipynb"
NotebookClient(nb, timeout=1200, kernel_name="fmcg", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, path)
print("Executed and saved:", path)
