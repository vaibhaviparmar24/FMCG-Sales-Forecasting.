"""Phase 20 (deviation D32) - descriptive multi-level evaluation by coherent bottom-up aggregation.

No model is retrained and no forecast is changed: the saved store x category forecasts and the actuals are summed over the
same non-missing cells (common mask) to the 8 levels {store x category, store, category, chain} x {week, 4-week block}.
Scope: test set B (origins 125-144, h 1-12). Accuracy % = 100 x (1 - WAPE) is a labelled presentation measure (D32 point 5).
Run: python -m src.evaluation.multilevel -> outputs/p20/{multilevel_metrics_all,multilevel_summary,accuracy_by_level}.csv,
                                             outputs/figures/p20_accuracy_by_level.png
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation import metrics as ev
from src.models import common as cm

P = cm.ROOT / "outputs" / "p20"
P.mkdir(parents=True, exist_ok=True)
FC = cm.ROOT / "outputs" / "forecasts" / "store_category"
SPACE = {"store x category": ["store_id", "category_id"], "store": ["store_id"], "category": ["category_id"], "chain": []}
TIME = {"week": "h", "4-week": "block"}
MODELS = [("M1", "E1", "M1 Seasonal naive"), ("M2", "E1", "M2 LightGBM"), ("M3", "E1", "M3 LSTM"),
          ("M4", "E1", "M4 PatchTST"), ("M5", "E1", "M5 STL-DCSInformer-ETS (base paper)"),
          ("M6", "E1", "M6 MSTL-TFT-ETS (proposed)"), ("M7", "E1", "M7 M6 + LightGBM correction"),
          ("M2", "P19", "M2 LightGBM (P19 tuned)"), ("M3", "P19", "M3 LSTM (P19 tuned)"),
          ("ENS_M4_M3_M2", "P19", "Ensemble M4+M3+M2 (P19)")]
LEVEL_ORDER = [f"{s}, {t}" for t in TIME for s in SPACE]


def level_metrics(S: pd.DataFrame) -> list[dict]:
    B = S[S["mask"] & S.origin.between(125, 144)].copy()
    B["block"] = (B.h - 1) // 4 + 1
    rows = []
    for t, tcol in TIME.items():
        for s, keys in SPACE.items():
            g = B.groupby(["origin", tcol] + keys, observed=True)[["y", "yhat"]].sum()
            e = g.yhat - g.y
            pos = g.y > 0
            rows.append({"level": f"{s}, {t}", "space": s, "time": t, "cells": len(g), "mean_actual": g.y.mean(),
                         "WAPE": e.abs().sum() / g.y.sum(), "MAE": e.abs().mean(), "RMSE": float(np.sqrt((e ** 2).mean())),
                         "MAPE_pos": float((e.abs()[pos] / g.y[pos]).mean()), "MAPE_excluded_zero_share": float(1 - pos.mean()),
                         "Bias": e.sum() / g.y.sum()})
    return rows


def main():
    rows = []
    for m, var, label in MODELS:
        seeds = sorted({int(f.stem.split("seed")[1]) for f in (FC / var).glob(f"{m}__seed*.parquet")})
        for s in seeds:
            for r in level_metrics(ev.scored(m, s, var)):
                rows.append({"model": label, "model_id": m, "variant": var, "seed": s, **r})
    A = pd.DataFrame(rows)
    A["accuracy_pct"] = 100 * (1 - A.WAPE)
    A.to_csv(P / "multilevel_metrics_all.csv", index=False)
    g = A.groupby(["level", "model"], sort=False)
    S = g[["cells", "mean_actual", "WAPE", "MAE", "RMSE", "MAPE_pos", "Bias", "accuracy_pct"]].mean()
    S = S.join(g.WAPE.std().rename("WAPE_sd")).join(g.seed.nunique().rename("n_seeds")).reset_index()
    S["level"] = pd.Categorical(S.level, LEVEL_ORDER, ordered=True)
    S = S.sort_values(["level", "WAPE"])
    S.to_csv(P / "multilevel_summary.csv", index=False)
    W = S.pivot(index="model", columns="level", values="accuracy_pct")[LEVEL_ORDER]
    W = W.loc[S[S.level == LEVEL_ORDER[0]].model]                       # sorted by base-level WAPE
    W.round(1).reset_index().to_csv(P / "accuracy_by_level.csv", index=False)
    Wa = S.pivot(index="model", columns="level", values="WAPE")[LEVEL_ORDER].loc[W.index]
    Wa.round(4).reset_index().to_csv(P / "wape_by_level.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    show = ["M4 PatchTST", "Ensemble M4+M3+M2 (P19)", "M3 LSTM (P19 tuned)", "M2 LightGBM", "M6 MSTL-TFT-ETS (proposed)",
            "M1 Seasonal naive", "M5 STL-DCSInformer-ETS (base paper)"]
    x = np.arange(len(LEVEL_ORDER))
    for mdl in show:
        ax.plot(x, W.loc[mdl].to_numpy(), marker="o", lw=1.6, label=mdl)
    ax.axhline(90, color="grey", ls="--", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([l.replace(", ", "\n") for l in LEVEL_ORDER], fontsize=8)
    ax.set_ylabel("Accuracy % = 100 x (1 - WAPE)\n(presentation measure, D32)")
    ax.set_title("Phase 20: forecast accuracy by aggregation level (test set B, mean of seeds)")
    ax.legend(fontsize=7, frameon=False, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(cm.ROOT / "outputs/figures/p20_accuracy_by_level.png", dpi=160)
    pd.set_option("display.width", 250)
    print(W.round(1).to_string()); print(Wa.round(4).to_string())


if __name__ == "__main__":
    print(cm.verify_approved())
    main()
    print(cm.verify_approved())
