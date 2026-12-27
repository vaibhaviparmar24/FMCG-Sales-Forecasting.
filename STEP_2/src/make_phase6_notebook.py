"""Builds and executes notebooks/Phase6_Feature_Engineering.ipynb.
Run from the project root:   python -m src.make_phase6_notebook
"""
import nbformat as nbf
from nbclient import NotebookClient

from src.utils.config import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Phase 6 — Feature Engineering (Groups A–G) and Three-Origin Leakage Test
**Methodology:** frozen Phase 3 v5, Section 4 · **Data:** provided FMCG transactional dataset (origin unverified) · **No model is trained.**

**The one rule behind every feature:** a feature used at forecast origin t0 may only use information available at the end of week t0.
- **L (lagged-only) features:** the row for week t is computed from weeks ≤ t only. Used at origin t0 = t.
- **K (known-future) features:** calendar facts and the planned promotion calendar of the **target** week, plus the regional holiday flag. `cat_seasonal_index` is also K: its value is chosen by the target's week-of-year, but it is computed from data ≤ t0.

| Step | Code | Output |
|---|---|---|
| 1 Build features | `src/features/build_features.py` | `data/features/*.parquet`, `feature_dictionary.csv` |
| 2 Validate features | `src/features/validate_features.py` | `outputs/features/feature_validation_checks.csv`, missingness, availability chart |
| 3 Leakage test | `src/features/leakage_test.py` | `outputs/features/leakage_test_results.csv`, label diagnostic |
| Direct rows (for LightGBM later) | `src/features/assemble.py` | `data/features/direct_sample_origin125.parquet` |

Terminal alternative: `python -m src.run_phase6`."""),
code("""import os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import pandas as pd
from IPython.display import Image, display
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 60); pd.set_option("display.max_colwidth", 120)
from src.utils.config import load_config
cfg = load_config()"""),
md("## Feature dictionary (every feature, its group, class and formula)"),
code("""from src.features.build_features import FEATURE_DICTIONARY
display(pd.DataFrame(FEATURE_DICTIONARY, columns=["feature", "group", "class", "formula", "source"]))"""),
md("""## Step 1 — Build the feature tables
- **A History:** `lag_k` = y at t0 − (k − 1).
- **B Rolling:** means and standard deviations over the last k weeks, skipping missing weeks and requiring at least half the window observed.
- **C Zero-sales:**
  - zero flag, zero frequency, consecutive zero weeks (a missing week stops the run), and demand frequency since the first sale;
  - all are computed cumulatively, so the "first sale" is only known once it has happened.
- **E Store:** store total units, 4-week mean, activity flag, 12-week trend, and share of zero category-weeks.
- **F Category:** chain-wide category trend and volatility, demand frequency, and the causal seasonal index.
- **G Price:**
  - category price index with expanding (≤ t0) unit-share weights;
  - the base is the first week by which every currently priced product had a price;
  - plus the change versus 4 weeks earlier, and price staleness.
- **G Promotion:** the chain-wide promotion calendar (K), and the realised promo share and discount per unit (L).
- **G External:** holiday (K) and weather/CPI/trend index at t0 (L)."""),
code("""from src.features.build_features import build_all
F = build_all()
L = F["L_store_category"]
display(L[(L.store_id == "ST0001") & (L.category_id == "CAT001")].head(8))"""),
md("""## Step 2 — Validate the features
Selected features are recomputed with **separate, explicit loops**, and the results must match:
- the lags;
- the rolling statistics (to float32 rounding);
- the zero features;
- the seasonal index;
- the price-index properties;
- the calendar and promotion plan;
- the direct-row structure."""),
code("""from src.features import validate_features
checks = validate_features.run(verbose=False)
display(checks)
display(pd.read_csv(ROOT / "outputs/features/feature_missingness_by_split.csv"))
display(Image(filename=str(ROOT / "outputs/features/feature_availability_by_week.png")))"""),
md("""Missing values in features come only from:
- the **warm-up** of a window (e.g. `lag_12` needs 12 weeks);
- the 1.3% of `uncertain_zero_missing_items` weeks;
- weeks with no sales lines (realised promotion share is undefined).

Nothing is imputed. LightGBM handles NaN natively; the neural models will get the input-fill value plus a missing indicator (methodology 3.6)."""),
md("""## Step 3 — Three-origin leakage test
Origins: **60** (early training), **110** (validation fold 2) and **140** (test). Two methods are used at each:
1. **Truncation:** all data after t0 is deleted, then every feature is rebuilt.
2. **Future poisoning:** all data after t0 is overwritten with random values (sales, classes, orders, item lines, prices, weather, CPI, trend), then every feature is rebuilt.

Every L feature for weeks ≤ t0, every seasonal index for origins ≤ t0, every K table and the direct input rows for origin t0 must be **identical** to the full-data build.

**Negative control:** a deliberately leaky feature (a centred 5-week mean, which uses weeks t + 1 and t + 2) must be **detected**. This shows the test can catch leakage."""),
code("""from src.features import leakage_test
lt, diag = leakage_test.run(verbose=False)
display(lt[["origin", "role", "method", "table", "n_feature_columns", "rows_compared", "cells_different", "status"]])
print("PASS:", (lt.status == "PASS").sum(), " FAIL:", (lt.status == "FAIL").sum(),
      " negative controls detected:", (lt.status == "DETECTED (expected)").sum(), "of 3")"""),
md("""### Disclosure: past labels depend on the training-period q
The frozen rule (methodology 3.5) estimates q **once** from training weeks 1–125. That q decides whether a past zero is `probable_zero` (0) or `uncertain_zero_missing_items` (NaN). The table shows how many past cells would change status if q were re-estimated only from weeks ≤ t0.
- At the **test** origin the answer is 0 by construction: q never uses test data.
- At training and validation origins it is small.

This is a property of the frozen labelling rule, reported for transparency. It is not a feature leak: the feature code itself passes the test above."""),
code("display(diag)"),
md("""## Direct multi-horizon rows (input format for LightGBM, built later)\n**54 inputs** = 33 L + 4 static categorical (`store_id`, `category_id`, `store_type`, `store_state`; always pandas *category* dtype with fixed category lists, never numeric) + `horizon` + 15 K + `cat_seasonal_index`. Target and labels (`target_week`, `y_target`, `zclass_target`, `eval_mask`) and `origin` are never inputs."""),
code("""from src.features.assemble import feature_columns, categorical_columns
D = pd.read_parquet(ROOT / "data/features/direct_sample_origin125.parquet")
cols = feature_columns(D)
print(D.shape, "| model inputs:", len(cols), "| categorical inputs:", categorical_columns(D))
print("store_id dtype:", D.store_id.dtype, "| non-input columns:", [c for c in D.columns if c not in cols])
display(pd.read_csv(ROOT / "outputs/features/direct_input_columns_breakdown.csv").groupby("group", sort=False).column.apply(list).to_frame("columns"))
display(D.head(3).T.head(60))"""),
md("""## Outputs of Phase 6

| Folder | Files |
|---|---|
| `data/features/` | `L_store_category.parquet` (217,170 × 38), `L_product.parquet` (31,200 × 32), `K_calendar.parquet`, `K_store_holiday.parquet`, `K_product_holiday.parquet`, `cat_seasonal_index.parquet`, `feature_dictionary.csv`, `direct_sample_origin125.parquet` |
| `outputs/features/` | `feature_validation_checks.csv`, `leakage_test_results.csv`, `label_dependence_diagnostic.csv`, `feature_missingness_by_split.csv`, `feature_summary_statistics.csv`, `feature_availability_by_week.png`, `direct_input_columns.csv` |

**No model was trained.**"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "fmcg", "display_name": "FMCG Forecasting (.venv)", "language": "python"}})
NotebookClient(nb, timeout=1800, kernel_name="fmcg", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, ROOT / "notebooks" / "Phase6_Feature_Engineering.ipynb")
print("Executed and saved: notebooks/Phase6_Feature_Engineering.ipynb")
