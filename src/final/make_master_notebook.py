"""Builds and executes FMCG_Sales_Forecasting_Final_Notebook.ipynb (integration_final/). Default workflow loads saved data,
models' forecasts and results; expensive retraining is an optional, disabled section. Run: python -m src.final.make_master_notebook"""
import nbformat as nbf
from nbclient import NotebookClient

from src.utils.config import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []
C += [md("""# FMCG Sales Forecasting — Final Master Notebook (Phases 1–23)
**M.Tech AI & Data Science — Manthan Kewlani.** This notebook covers the provided FMCG transactional dataset (origin unverified): 1,400 store × category weekly series, forecast 1–12 weeks ahead.

**How this notebook works:**
- By default it **loads saved data, saved forecasts and saved results**, and recomputes the key validation numbers live, so you can check them.
- Full model retraining takes hours on 2 CPU cores. It is an optional section at the end, switched off with `RUN_TRAINING = False`.
- **Evidence types.** *Validation* (folds 1–3) is the basis of every decision. *Test set B* (weeks 126–156) was scored in Phases 15–21 and reused, so it is not independent evidence; this notebook only reads those saved results. The *test-period forecasts* of the final configuration C4a are stored **unscored**.
- 100 − WAPE is shown only as a labelled descriptive score, never as accuracy."""),
      code("""import os, sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd()
while not (ROOT / "configs" / "config.yaml").exists():   # works from notebooks/, integration_final/ or the project root
    ROOT = ROOT.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
from src.models import common as cm
I = ROOT / "integration_final"; T = I / "tables"
RUN_TRAINING = False      # True = retrain models (hours on CPU); False = use saved forecasts and results
print("project root:", ROOT); print(cm.verify_approved())""")]
C += [md("""## 1. Phases 1–4: data audit, methodology and environment
- **Raw data.** The 14 raw CSV files are checked against their SHA-256 checksums.
- **Methodology.** Methodology v5 is frozen (`docs/Methodology_v5_FROZEN.md`). Deviations D12–D35 are in `reports/deviations_log.md`."""),
      code("""raw = sorted((ROOT / "data/raw").glob("*.csv"))
print(pd.DataFrame({"file": [p.name for p in raw], "MB": [round(p.stat().st_size / 1e6, 2) for p in raw]}).to_string(index=False))
oi_rows = sum(1 for _ in open(ROOT / "data/raw/ORDER_ITEM.csv")) - 1
print("ORDER_ITEM data rows:", oi_rows, "(= spreadsheet row limit -> truncated export)")""")]
C += [md("""## 2. Phase 5: preprocessing (weekly panel, zero vs missing)
- **Weekly panel.** Sunday–Saturday weeks; week 1 = 2023-02-26.
- **Missing vs zero.** Missing classes are masked and never treated as zero. Inputs use a causal input-fill."""),
      code("""p = pd.read_parquet(ROOT / "data/processed/panel_store_category.parquet")
print(p.shape, "stores", p.store_id.nunique(), "categories", p.category_id.nunique(), "weeks", p.week.min(), "-", p.week.max())
display(p.zclass_label.value_counts().to_frame("cells"))
print("missing share weeks 1-125:", round(p[p.week <= 125].is_missing.mean(), 4))""")]
C += [md("""## 3. Phase 6: features (54 leakage-tested inputs)"""),
      code("""from src.features.assemble import feature_columns
from src.models.m2_lightgbm import build
X = build(); cols = [c for c in feature_columns(X) if c != "sid"]
print(len(cols), "inputs:", cols)""")]
C += [md("""## 4. Phases 7–8: store and product zero-sales analyses (saved results)"""),
      code("""print(open(ROOT / "outputs/store_analysis/phase7_findings_summary.txt").read()[:2500])
print(open(ROOT / "outputs/product_analysis/phase8_findings_summary.txt").read()[:2500])""")]
C += [md("""## 5. Exploratory data analysis"""),
      code("""display(Image(filename=str(I / "figures/eda_overview.png"))); display(Image(filename=str(I / "figures/eda_series_distribution.png")))""")]
C += [md("""## 6. The seven original models (Phases 9–14)
| Model | Idea |
|---|---|
| M1 seasonal naive | Forecast = the same week last year (with fallbacks). |
| M2 LightGBM (Tweedie) | One global tree model with the 54 inputs; the horizon is a feature. |
| M3 LSTM seq2seq | Encoder over 52 past weeks, decoder over known-future inputs. |
| M4 PatchTST | 52 weeks cut into 13 patches of 8 weeks, then a Transformer encoder. |
| M5 STL-DCSInformer-ETS | The base paper: STL(52), Informer for trend and remainder, ETS for the seasonal part. |
| M6 MSTL-TFT-ETS (proposed) | No seasonal period was eligible, so it ran as a Temporal Fusion Transformer with P10/P50/P90 outputs. |
| M7 | M6 plus a LightGBM residual corrector. |

**Training.** Two-stage protocol: stage A early-stops on fold 3; the final model is trained on weeks ≤ 125. Seeds are 42, 123 and 2025. Saved forecasts are in `outputs/forecasts/`, and trained weights in `models/`."""),
      code("""S = pd.read_csv(ROOT / "outputs/metrics/e1_summary.csv")
display(S[S.view == "B"][["model", "WAPE_mean", "MAE_mean", "RMSE_mean", "MASE_mean", "MAPE_pos_mean", "Bias_mean", "WAPE_sd", "n_seeds"]].sort_values("WAPE_mean").round(4))
print("Test set B = previously reused test weeks (Phases 15-21): documentation, not independent evidence.")""")]
C += [md("""## 7. Individual model outputs: fold-3 validation, recomputed live
- **Rows.** The same 108,371 rows for every model: origins 113–124, targets 114–125.
- **Sources.** Forecasts are read from `integration_final/Individual_Model_Outputs/validation_forecasts_fold3/`, which holds seed 42 or the deterministic run.
- **Below:** the table of all seeds (built by `src/final/model_tables.py`), then a live recomputation for the seed-42 files."""),
      code("""from src.p22 import common as c22
V = pd.read_csv(T / "validation_fold3_metrics.csv"); display(V[["model_id", "model", "WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias", "n_seeds"]].round(4))
live = []
for f in sorted((I / "Individual_Model_Outputs/validation_forecasts_fold3").glob("*.csv")):
    d = pd.read_csv(f).rename(columns={"actual": "y", "forecast": "yhat"})
    live.append({"file": f.name, **{k: round(v, 4) for k, v in c22.metrics(d).items() if k in ("n", "WAPE", "MAE", "RMSE", "Bias")}})
display(pd.DataFrame(live))
bs = pd.read_csv(T / "validation_fold3_metrics_by_seed.csv")
chk = pd.DataFrame(live).assign(model_id=lambda x: x.file.str.split("_fold3").str[0], seed=lambda x: x.file.str.extract(r"seed(\\d+)")[0].astype(int))
m = chk.merge(bs, on=["model_id", "seed"], suffixes=("_live", "_saved"))
print("max |live - saved| WAPE:", float((m.WAPE_live - m.WAPE_saved).abs().max()))""")]
C += [md("""### Reproducing M1 and M7 fold-3 forecasts from the frozen code
- M1 is re-run without saving.
- M7's fold-3 forecasts are re-derived from the frozen retention step; the result must equal the WAPE logged in E1."""),
      code("""from src.final import model_tables as mt
F1 = mt._silent_m1(range(113, 125)); print("M1 rows:", len(F1))
d, w7 = mt.m7_fold3(42); print("M7 seed 42 fold-3 WAPE recomputed:", w7, "| logged in E1:", json.load(open(T / "reproduction_checks.json"))["m7_fold3_logged_in_E1"]["42"])""")]
C += [md("""## 8. Individual model graphs (actual vs forecast, horizon-wise WAPE)"""),
      code("""for m in ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "ENS21", "C4a", "D3"]:
    display(Image(filename=str(I / f"Individual_Model_Outputs/graphs/{m}_validation_actual_vs_forecast.png"), width=900))""")]
C += [md("""## 9. Phases 19–23: improvement experiments (saved results)"""),
      code("""print("Phase 19:"); display(pd.read_csv(ROOT / "outputs/p19/test_summary.csv").round(4))
print("Phase 20 (multi-level, descriptive):"); display(pd.read_csv(ROOT / "outputs/p20/accuracy_by_level.csv"))
print("Phase 21:"); display(pd.read_csv(ROOT / "outputs/p21/test_summary.csv").round(4))
print("Phase 22 selection rule:"); display(pd.read_csv(ROOT / "outputs/p22/report/selection_rule.csv"))
print("Phase 23 selection rule:"); display(pd.read_csv(ROOT / "outputs/p23/selection_rule_check.csv").round(5))""")]
C += [md("""## 10. Final selection: C4a, recomputed live from earlier-fold parameters
**C4a:** w × PatchTST + (1 − w) × LightGBM-median, then multiplied by the volume-tercile factor. Every parameter is fitted on earlier folds only. D3 was rejected under the D35 rules."""),
      code("""from src.p23 import experiments as p23
res = []
for s in cm.SEEDS:
    J = p23.load(s)
    for ef in (2, 3):
        ev, out, prm = p23.candidates(J, ef)
        res.append({"seed": s, "fold": ef, "C4a": p23.wape(out["REF_C4a"], ev.y), "D3": p23.wape(out["D3_tercile_weights_with_tercile_scaling"], ev.y),
                    "LightGBM-median": p23.wape(out["REF_LightGBM_median_alone"], ev.y), "w_patchtst": prm["w_global"], "C4a factors": prm["C4a"]})
R = pd.DataFrame(res); display(R.round(5))
print(json.dumps(json.load(open(ROOT / "outputs/p23/selection_p23.json")), indent=1))
po = pd.read_csv(ROOT / "outputs/p23/validation_comparison_overall_folds2_3.csv").set_index("candidate").loc["REF_C4a"]
print(f"C4a pooled folds 2-3 WAPE {po.WAPE:.4f} -> descriptive 100-WAPE score {100 * (1 - po.WAPE):.2f} (NOT forecasting accuracy)")""")]
C += [md("""## 11. Supplementary demand classification (confusion matrices)
- **Thresholds.** Tertiles of training weeks 1–113, recomputed here and checked against the frozen file.
- **Supplementary only.** This is not forecasting accuracy."""),
      code("""from sklearn.metrics import confusion_matrix, f1_score
th = json.load(open(I / "Confusion_Matrix_Outputs/thresholds.json"))
Y = cm.load_level()["Y"][:, :113]; y = Y[~np.isnan(Y)]; t1, t2 = np.quantile(y, [1/3, 2/3])
print("thresholds recomputed:", t1, t2, "| frozen:", th["t1"], th["t2"])
cls = lambda x: np.where(x <= t1, 0, np.where(x <= t2, 1, 2))
rows = []
for f in sorted((I / "Individual_Model_Outputs/validation_forecasts_fold3").glob("*.csv")):
    d = pd.read_csv(f); a, p_ = cls(d.actual.to_numpy()), cls(d.forecast.to_numpy())
    rows.append({"model": f.name.split("_fold3")[0], "accuracy": (a == p_).mean(), "macro_F1": f1_score(a, p_, average="macro")})
L = pd.DataFrame(rows).sort_values("macro_F1", ascending=False); display(L.round(4))
saved = pd.read_csv(I / "Confusion_Matrix_Outputs/classification_metrics_summary.csv").set_index("model_id")
print("max |live - saved| macro-F1:", float((L.set_index("model").macro_F1 - saved.macro_F1).abs().max()))
display(Image(filename=str(I / "Confusion_Matrix_Outputs/heatmaps/C4a_confusion_matrix.png")))""")]
C += [md("""## 12. Model comparison by aggregation level (test set B, previously reused)"""),
      code("""display(pd.read_csv(T / "best_model_per_level.csv"))""")]
C += [md("""## 13. Proposed model architecture
See `Proposed_Model_Architecture_and_Methodology.pdf`. The designed MSTL-TFT-ETS ran as a TFT, because the pre-registered seasonality test found no eligible period."""),
      code("""for f in ["proposed_m6.png", "c4a.png", "lineage.png"]:
    display(Image(filename=str(I / "diagrams" / f), width=800))""")]
C += [md("""## 14. Optional: retraining (disabled by default)
Set `RUN_TRAINING = True` to retrain. This takes several hours on 2 CPU cores. The commands are the ones that were actually executed (see `HOW_TO_RUN_THE_PROJECT.pdf`)."""),
      code("""CMDS = ["python -m src.models.m1_seasonal_naive", "python -m src.models.m2_lightgbm",
        "python -m src.models.plain_deep --model M3 --seed 42", "python -m src.models.plain_deep --model M4 --seed 42",
        "python -m src.models.decomp_deep --model M5 --seed 42", "python -m src.models.plain_deep --model M6 --seed 42",
        "python -m src.models.m7_residual --seed 42"]
if RUN_TRAINING:
    import subprocess
    for c in CMDS:
        print(c); subprocess.run(c, shell=True, check=True, cwd=ROOT)
else:
    print("RUN_TRAINING is False - saved forecasts and models are used. Commands:"); print("\\n".join(CMDS))
print(cm.verify_approved())""")]
nb = nbf.v4.new_notebook(cells=C, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
out = ROOT / "integration_final/FMCG_Sales_Forecasting_Final_Notebook.ipynb"
nbf.write(nb, out)
err = [c for c in nb.cells if c.cell_type == "code" and any(o.get("output_type") == "error" for o in c.get("outputs", []))]
print("executed:", out, "code cells:", sum(c.cell_type == "code" for c in nb.cells), "error cells:", len(err))
