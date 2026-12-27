"""Individual model outputs: graphs (from saved forecasts), per-model sections, PDF source. Run: python -m src.final.individual"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.final.model_tables import I, T, NAME, INVENTORY
from src.final.model_text import DESC
from src.models import common as cm

O = I / "Individual_Model_Outputs"
G = O / "graphs"
G.mkdir(parents=True, exist_ok=True)
VF = O / "validation_forecasts_fold3"
EXAMPLE = ("ST0027", "CAT001")


def fig_validation(mid):
    f = sorted(VF.glob(f"{mid}_fold3_validation_seed*.csv"))[0]
    d = pd.read_csv(f)
    h1 = d[d.h == 1].groupby("target_week")[["actual", "forecast"]].sum()
    ex = d[(d.store_id == EXAMPLE[0]) & (d.category_id == EXAMPLE[1]) & (d.h == 1)].sort_values("target_week")
    H = pd.read_csv(T / "validation_fold3_wape_by_horizon.csv", index_col=0).loc[mid]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    ax[0].plot(h1.index, h1.actual, "o-", label="Actual", color="#333"); ax[0].plot(h1.index, h1.forecast, "s--", label="Forecast", color="#2e5c8a")
    ax[0].set_title("All 1,400 series, h = 1 (sum)", fontsize=9); ax[0].set_xlabel("Target week (validation)"); ax[0].legend(fontsize=7)
    ax[1].plot(ex.target_week, ex.actual, "o-", color="#333", label="Actual"); ax[1].plot(ex.target_week, ex.forecast, "s--", color="#2e5c8a", label="Forecast")
    ax[1].set_title(f"Example series {EXAMPLE[0]} x {EXAMPLE[1]}, h = 1", fontsize=9); ax[1].set_xlabel("Target week"); ax[1].legend(fontsize=7)
    ax[2].bar(H.index.astype(int), H.values, color="#2e5c8a"); ax[2].set_ylim(0.3, max(0.7, H.max() + 0.02))
    ax[2].set_title("Validation WAPE by horizon", fontsize=9); ax[2].set_xlabel("Horizon (weeks)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=7)
    fig.suptitle(f"{mid} - {NAME[mid]} (fold-3 validation: origins 113-124, targets 114-125; file {f.name})", fontsize=9)
    fig.tight_layout(); p = G / f"{mid}_validation_actual_vs_forecast.png"; fig.savefig(p, dpi=130); plt.close(fig)
    return p


def fig_test_reused(mid, model, variant):
    """Only for models without validation forecasts (reconciliation variants): previously scored test set B."""
    from src.evaluation import metrics as ev
    S = pd.concat([ev.scored(model, s, variant).assign(seed=s) for s in cm.SEEDS])
    S = S[S["mask"] & S.origin.between(125, 144)]
    h1 = S[(S.h == 1) & (S.seed == 42)].groupby("target_week")[["y", "yhat"]].sum()
    H = S.groupby("h").apply(lambda g: (g.yhat - g.y).abs().sum() / g.y.sum(), include_groups=False)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(h1.index, h1.y, "o-", color="#333", label="Actual"); ax[0].plot(h1.index, h1.yhat, "s--", color="#a33", label="Forecast")
    ax[0].set_title("All series, h = 1 (sum), seed 42", fontsize=9); ax[0].legend(fontsize=7); ax[0].set_xlabel("Target week (test set B)")
    ax[1].bar(H.index, H.values, color="#a33"); ax[1].set_ylim(0.3, 0.5); ax[1].set_title("Test-B WAPE by horizon (mean of seeds)", fontsize=9)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=7)
    fig.suptitle(f"{mid} - previously reused test set B (scored in Phase 21; shown for documentation, no decision taken)", fontsize=9)
    fig.tight_layout(); p = G / f"{mid}_testB_previously_reused_actual_vs_forecast.png"; fig.savefig(p, dpi=130); plt.close(fig)
    return p


def pipe(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.4f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(out)


def main():
    V = pd.read_csv(T / "validation_fold3_metrics.csv").set_index("model_id")
    TB = pd.read_csv(T / "test_setB_metrics_previously_reused.csv").set_index("model_id")
    th = pd.read_csv(T / "test_setB_wape_by_horizon_previously_reused.csv").set_index("model_id")
    inv = pd.read_csv(T / "model_inventory.csv").set_index("model_id")
    md = ["# Individual Model Results", "",
          "**FMCG Sales Forecasting — every genuinely trained and evaluated model, Phases 1–23.** All numbers are read or recomputed from saved project outputs; nothing is estimated.",
          "",
          "**Two kinds of evidence are kept apart:**",
          "- **(V) Fold-3 validation.** Origins 113–124, targets 114–125, the same 108,371 scoring rows for every model. Ensemble weights (ENS19, ENS21) and the early stopping of the deep and LightGBM models were chosen on this fold, so these values are partly in-sample. C4a and D3 take their calibration parameters from folds 1–2.",
          "- **(T) Test set B.** Origins 125–144, horizons 1–12. These weeks were scored in Phases 15–21 and reused across phases; they are **not** independent confirmation. Phases 22–23 did not read them.",
          "",
          "**Metric definitions:**",
          "- WAPE = Σ|e| / Σy.",
          "- MASE uses the frozen training-period naive scale.",
          "- MAPE is computed on y > 0 only; the excluded zero share is about 1.5 %.",
          "- Bias = Σ(forecast − actual) / Σy.",
          "- 100 − WAPE is not used as accuracy.", "",
          "[[table:integration_final/tables/model_inventory.csv|model_id,model,family,phase,final_status|Table 1 Model inventory]]", "", "[[pagebreak]]"]
    for k, (mid, name, fam, phase, typ, status, reason) in enumerate(INVENTORY, 1):
        d = DESC[mid]
        md += [f"## {k}. {mid} — {name}", "",
               f"- **Model type:** {typ}. **Family:** {fam}. **Phase:** {phase}.",
               f"- **Architecture / how it works:** {d['arch']}",
               f"- **Input features:** {d['inputs']}",
               f"- **Training and validation setup:** {d['setup']}", ""]
        rows = []
        if mid in V.index:
            v = V.loc[mid]
            rows.append({"evidence": "V fold-3 validation (mean of seeds)", "WAPE": v.WAPE, "MAE": v.MAE, "RMSE": v.RMSE, "MASE": v.MASE,
                         "MAPE_pos": v.MAPE_pos, "Bias": v.Bias, "seeds": int(v.n_seeds)})
        if mid in TB.index:
            t = TB.loc[mid]
            rows.append({"evidence": "T test set B (previously reused)", "WAPE": t.WAPE, "MAE": t.MAE, "RMSE": t.RMSE, "MASE": t.MASE,
                         "MAPE_pos": t.MAPE_pos, "Bias": t.Bias, "seeds": int(t.n_seeds)})
        md += [pipe(pd.DataFrame(rows)), "", "MAPE_pos is a fraction: 0.65 = 65 %.", ""]
        hz = []
        Hv = pd.read_csv(T / "validation_fold3_wape_by_horizon.csv", index_col=0)
        if mid in Hv.index:
            r = Hv.loc[mid]
            hz.append({"evidence": "V", "h1-4": r[[str(i) for i in range(1, 5)]].mean(), "h5-8": r[[str(i) for i in range(5, 9)]].mean(),
                       "h9-12": r[[str(i) for i in range(9, 13)]].mean()})
        if mid in th.index:
            r = th.loc[mid]
            hz.append({"evidence": "T", "h1-4": r["B_h1-4"], "h5-8": r["B_h5-8"], "h9-12": r["B_h9-12"]})
        if hz:
            md += ["**Horizon-wise WAPE.** V rows show the unweighted mean of the per-horizon WAPEs; T rows show the pooled bucket WAPE.", "",
                   pipe(pd.DataFrame(hz)), ""]
        if mid in V.index:
            p = fig_validation(mid)
        else:
            src = {"ENS21-REC": ("ENS21_REC_WLS_var", "P21"), "M4-REC": ("M4_REC_WLS_var", "P21")}[mid]
            p = fig_test_reused(mid, *src)
        md += [f"[[fig:{p.relative_to(cm.ROOT)}|Figure {k}. {mid}: actual vs forecast and horizon-wise WAPE]]", "",
               f"- **Strengths:** {d['strengths']}", f"- **Weaknesses:** {d['weaknesses']}",
               f"- **Final decision:** {status}. {reason}", "", "[[pagebreak]]"]
    (I / "docs").mkdir(exist_ok=True)
    open(I / "docs/Individual_Model_Results.md", "w").write("\n".join(md))
    print("ok", len(INVENTORY))


if __name__ == "__main__":
    main()
