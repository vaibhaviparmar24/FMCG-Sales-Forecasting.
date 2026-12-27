"""Builds and executes notebooks/Phase8_Product_Zero_Sales_Root_Cause.ipynb.
Run from the project root:   python -m src.make_phase8_notebook
"""
import nbformat as nbf
from nbclient import NotebookClient

from src.utils.config import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Phase 8 — Product-wise Zero-Sales Analysis and Root-Cause Investigation
**Methodology:** frozen Phase 3 v5, Sections 5.4 and 7.1–7.4, with the approved operational clarifications **D16–D21** and the approved deviation **D22**
(`reports/deviations_log.md`) · **Data:** provided FMCG transactional dataset (origin unverified).
**This is descriptive analysis. No forecasting model is trained.**

**Unit:** store × product pair (140 stores × 200 products = 28,000 pairs), active store-weeks only.

**Week types (D16):**

| Type | Definition | Treatment |
|---|---|---|
| Pre-activity | before the store's first order | no row; excluded from everything |
| Possible interruption | zclass 5: the store had no orders | not a zero, not an active week; breaks runs; makes windows incomplete |
| Missing / uncertain | zclass 3–4 | never a zero; breaks runs (frozen); makes windows incomplete |
| Zero-sales week | zclass 2 (probable zero) | the **only** week type counted as a zero |
| Non-zero week | zclass 0–1 | class 1 = lower bound |

**Detectors:**
- **Statistical tests** (enter the root-cause table): exact longest-zero-run test and Hamed–Rao Mann–Kendall, both with Benjamini–Hochberg at 5%.
- **Heuristic flags** (sudden drop, discontinuation, spike): enter the table only if the permutation calibration shows they are distinguishable from chance.

Root-cause wording is associative (“coincided with”). Inventory is always “insufficient evidence”; no closure, stock-out or delisting is claimed.

Terminal alternative: `python -m src.run_phase8`."""),
code("""import os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import time
import pandas as pd
from IPython.display import Image, display
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 160)
from src.utils.config import load_config
from src.analysis import validate_product_analysis as vpa
cfg = load_config()
T0 = time.time()
print(cfg["zero_sales_analysis"])
ok, det = vpa.checksums_ok(); print("Checksums before:", det, "| D16-D21 logged:", vpa.deviations_logged())
assert ok and vpa.deviations_logged()"""),
md("""## Step 1 — Pair profile, statistical tests and heuristic flags
`src/analysis/product_patterns.py` builds dense 28,000 × 156 arrays from the approved store × product panel and computes:
- ADI = evaluable active weeks / non-zero weeks; CV² = population variance / mean² of non-zero units; demand class (1.32 / 0.49);
- zero-sales % and averages over evaluable active weeks only;
- quarter shares in 2024 (weeks 46–97) and 2025 (weeks 98–149), peak and low quarter (ties → not evaluable, D17);
- the exact longest-zero-run p-value on weeks 46–156, BH across pairs;
- Mann–Kendall on 27 non-overlapping 4-week blocks (weeks 49–156) with the Hamed–Rao factor **floored at 1 (D22: n/n\*_used = max(1, n/n\*_raw))**, BH across pairs and across the 200 products;
- the sudden-drop, discontinuation and spike flags (D19)."""),
code("""from src.analysis import product_patterns as pp
P = pp.run(cfg, verbose=True)
prof, zr, tp, lc = P["profile"], P["zero_runs"], P["trend_pairs"], P["lifecycle"]"""),
md("### Pair profile (denominators: evaluable active weeks; missing and interruption weeks excluded)"),
code("""display(prof[["store_id", "product_id", "rows", "active_weeks", "evaluable_weeks", "zero_weeks", "nonzero_weeks", "missing_weeks",
              "interruption_weeks", "zero_sales_pct", "mean_units_evaluable", "ADI", "CV2", "demand_class",
              "seasonal_demand", "low_quarter_status"]].head(8))
display(prof[["zero_sales_pct", "zero_sales_pct_rampup", "zero_sales_pct_postramp", "ADI", "CV2", "mean_nz"]].describe().round(3))
print("Demand class:", prof.demand_class.value_counts().to_dict(),
      "| class changes if interruption weeks counted as zeros:", int((prof.demand_class != prof.demand_class_sens).sum()))
print("Seasonal demand:", prof.seasonal_demand.value_counts().to_dict())
print("Low quarter status:", prof.low_quarter_status.value_counts().to_dict())
display(Image(filename=str(ROOT / "outputs/product_analysis/figures/adi_cv2_scatter.png")))"""),
md("""**Reading:** every pair is intermittent or lumpy (ADI > 1.32). ADI is a **demand-pattern descriptor**, not proof of a root cause (D18)."""),
md("## Unusual zero run (exact test, BH 5%)"),
code("""print("Tested:", int(zr.tested.sum()), "| alerts:", int(zr.unusual_run_alert.sum()),
      "| smallest p:", f"{zr.p_run.min():.3g}", "| smallest q:", f"{zr.q_bh.min():.3g}")
display(zr.sort_values("p_run").head(8))
display(Image(filename=str(ROOT / "outputs/product_analysis/figures/zero_run_pvalues.png")))"""),
md("""**Reading:** the smallest p-value (5.5 × 10⁻⁵) is far above the first BH threshold (0.05 / 28,000 ≈ 1.8 × 10⁻⁶). No pair has a longest zero run that is unusual for its own sparsity."""),
md("## Declining demand (Mann–Kendall, Hamed–Rao factor floored at 1 — D22, BH 5%) and product lifecycle"),
code("""print("Pairs eligible:", int(tp.eligible.sum()), "| tested:", int(tp.variance_defined.sum()),
      "| raw factor < 1 floored:", int((tp.eligible & (tp.n_over_nstar_raw < 1)).sum()),
      "| smallest BH q:", round(tp.q_bh.min(), 3), "| declining:", int(tp.declining.sum()))
display(tp.sort_values("q_bh").head(8)[["store_id", "product_id", "n_blocks", "S", "var_S", "n_over_nstar_raw",
                                        "n_over_nstar_used", "Z", "p", "q_bh", "sen_slope", "declining"]])
print("Products: tested", int(lc.variance_defined.sum()), "| declining", int(lc.declining.sum()),
      "| not declining:", lc.product_id[~lc.declining].tolist())"""),
md("""### D22 justification and sensitivity analysis
The Hamed–Rao factor n/n* multiplies Var(S). With only 27 blocks, screening 26 noisy lag autocorrelations at 5% often keeps a spurious **negative** lag, so the unfloored factor falls below 1 and **shrinks** the variance.
The table below gives (1) the real-data result under the D22 floor (used), the unfloored frozen formula and no correction, and (2) the shuffled-blocks null (5 replicates, seed 42), where every discovery is false by construction."""),
code("""from src.analysis import phase8_outputs as po
od = pp.out_dir(cfg)
diag = po.mk_diagnostic(cfg, od)
display(diag.drop(columns="note"))
print("Share of real pairs with raw factor < 1:", round(float((tp.n_over_nstar_raw[tp.eligible] < 1).mean()), 4))
display(Image(filename=str(ROOT / "outputs/product_analysis/figures/mk_z_distribution.png")))"""),
md("""**Reading:**
- On shuffled blocks the unfloored formula produces about 200 false BH discoveries per replicate; the D22 floor produces none, and its share of p < 0.05 stays at or below the nominal 5%.
- On the real data the unfloored formula gives 296 BH discoveries (219 declining) against 191–214 false ones on shuffled blocks, so most of its discoveries are at the false-discovery level of that formula; under D22 **no store × product pair is declining** after BH.
- Descriptively, S < 0 in about 64% of pairs and nominal p < 0.05 (no FDR) is slightly above the shuffled level, mostly with negative slopes: a weak, widespread downward tendency consistent with the chain-wide product declines, but no single pair is distinguishable from noise.
- The product-level lifecycle result is robust across variants (195–197 of 200 products decline chain-wide); D22 gives 197."""),
md("## Heuristic flags and permutation calibration (1,000 pairs × 20 copies, seed 42)"),
code("""from src.analysis import product_calibration as pc
C = pc.run(cfg, d=P["dense"], verbose=False)
display(C["calibration"].drop(columns=["note"]))
print("Sudden-drop flag-weeks:", len(P["drops"]), "| episodes:", len(P["episodes"]), "| discontinuation:", len(P["discontinuation"]),
      "| spikes:", len(P["spikes"]))
display(Image(filename=str(ROOT / "outputs/product_analysis/figures/permutation_calibration.png")))
display(Image(filename=str(ROOT / "outputs/product_analysis/figures/flag_onsets_per_week.png")))"""),
md("""**Reading:** no heuristic flag is above all 20 null counts, so none enters the root-cause table (frozen 7.4). The spike calibration is degenerate by construction (observed = null in every copy); spikes stay descriptive (D19)."""),
md("## Step 3 — Evidence checks (frozen 7.2) and the root-cause table (frozen 7.3)"),
code("""from src.analysis import root_cause as rc
R = rc.run(cfg, P=P, cal=C["calibration"], verbose=True)
tab, mat = R["table"], R["matrix"]
print("Root-cause table rows:", len(tab), "| columns:", list(tab.columns[:7]))
display(tab.head(4))
display(mat.filter(like="_status").apply(lambda c: c.value_counts()).fillna(0).astype(int).T)
display(Image(filename=str(ROOT / "outputs/product_analysis/figures/evidence_rule_frequency.png")))"""),
md("""**Reading:**
- The root-cause table is **empty** (header with the 7 frozen columns only): no zero-run alert, no declining pair under D22, and no heuristic flag distinguishable from chance.
- No evidence class is assigned because there is no finding. This is the result, not a failure: nothing is reported as a root cause without a statistically supported finding.
- The evidence rules (price, promotion, marketing, external, customers, seasonality, historical demand, lifecycle) are still exercised on real windows by the 50 validation probes in P10/P16; probes are not findings."""),
md("### Example pairs"),
code("""display(Image(filename=str(ROOT / "outputs/product_analysis/figures/example_pairs.png")))"""),
md("""## Step 4 — Independent validation P1–P16
Each check recomputes the result through a different code path (pandas long format, scipy/statsmodels, Monte Carlo, brute force, direct reads of the interim files)."""),
code("""v = vpa.run(cfg, t_start=T0, verbose=False)
display(v)
print("PASS:", (v.status == "PASS").sum(), "FAIL:", (v.status == "FAIL").sum())
assert (v.status == "PASS").all()"""),
md("## Step 5 — Summaries and findings"),
code("""B = po.build(cfg, verbose=False)
display(B["summary"])
display(B["chain"])
print(B["text"])
print("Output completion:", B["checks"].status.value_counts().to_dict())"""),
md("## Approved files unchanged"),
code("""ok, det = vpa.checksums_ok(); print("Checksums after:", det); assert ok"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
path = ROOT / "notebooks" / "Phase8_Product_Zero_Sales_Root_Cause.ipynb"
NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, path)
print("Executed notebook written:", path)
