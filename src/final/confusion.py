"""Supplementary demand-level classification (NOT a forecasting accuracy measure).
Thresholds: tertiles of observed store x category weekly units in training weeks 1-113 (fold-3 training data), frozen
before any validation row is classified; identical thresholds for actual and forecast. Evaluation rows: the common fold-3
validation rows (origins 113-124, targets 114-125). Forecasts: seed 42 (or the single deterministic run).
Run: python -m src.final.confusion"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.final.model_tables import I, NAME
from src.models import common as cm

O = I / "Confusion_Matrix_Outputs"
(O / "heatmaps").mkdir(parents=True, exist_ok=True)
(O / "csv").mkdir(exist_ok=True)
VF = I / "Individual_Model_Outputs/validation_forecasts_fold3"
LAB = ["Low", "Medium", "High"]


def thresholds():
    Y = cm.load_level()["Y"][:, :113]
    y = Y[~np.isnan(Y)]
    t1, t2 = np.quantile(y, [1 / 3, 2 / 3])
    share = {"Low": float((y <= t1).mean()), "Medium": float(((y > t1) & (y <= t2)).mean()), "High": float((y > t2).mean())}
    info = {"method": "tertiles (1/3, 2/3 quantiles) of all observed store x category weekly units, weeks 1-113 (training data of fold 3); "
                      "missing weeks excluded; Low: y <= t1, Medium: t1 < y <= t2, High: y > t2; same rule for forecasts",
            "t1": float(t1), "t2": float(t2), "n_training_values": int(len(y)), "training_class_shares": share,
            "frozen_before_validation": True}
    json.dump(info, open(O / "thresholds.json", "w"), indent=1)
    return t1, t2, info


def cls(x, t1, t2):
    return np.where(x <= t1, 0, np.where(x <= t2, 1, 2))


def main():
    t1, t2, info = thresholds()
    rows, per, keys = [], [], None
    files = sorted(VF.glob("*_fold3_validation_seed*.csv"))
    for f in files:
        k = set(map(tuple, pd.read_csv(f, usecols=["sid", "origin", "h"]).to_numpy()))
        keys = k if keys is None else keys & k
    for f in files:
        mid = f.name.split("_fold3")[0]
        d = pd.read_csv(f)
        assert len(d) == len(keys)
        a, p = cls(d.actual.to_numpy(), t1, t2), cls(d.forecast.to_numpy(), t1, t2)
        C = confusion_matrix(a, p, labels=[0, 1, 2])
        pr, rc, f1, sup = precision_recall_fscore_support(a, p, labels=[0, 1, 2], zero_division=0)
        mp, mr, mf, _ = precision_recall_fscore_support(a, p, labels=[0, 1, 2], average="macro", zero_division=0)
        wp, wr, wf, _ = precision_recall_fscore_support(a, p, labels=[0, 1, 2], average="weighted", zero_division=0)
        acc = float(np.trace(C) / C.sum())
        pd.DataFrame(C, index=[f"actual_{l}" for l in LAB], columns=[f"pred_{l}" for l in LAB]).to_csv(O / f"csv/{mid}_counts.csv")
        rn = C / C.sum(1, keepdims=True)
        cn = C / np.maximum(C.sum(0, keepdims=True), 1)
        pd.DataFrame(rn, index=[f"actual_{l}" for l in LAB], columns=[f"pred_{l}" for l in LAB]).round(4).to_csv(O / f"csv/{mid}_row_normalised.csv")
        pd.DataFrame(cn, index=[f"actual_{l}" for l in LAB], columns=[f"pred_{l}" for l in LAB]).round(4).to_csv(O / f"csv/{mid}_column_normalised.csv")
        rows.append({"model_id": mid, "model": NAME[mid], "seed_file": f.name.split("seed")[1].split(".")[0], "n": int(C.sum()),
                     "classification_accuracy": acc, "macro_precision": mp, "macro_recall": mr, "macro_F1": mf,
                     "weighted_precision": wp, "weighted_recall": wr, "weighted_F1": wf,
                     "low_predicted_as_medium_or_high": float(rn[0, 1:].sum()), "high_predicted_as_low_or_medium": float(rn[2, :2].sum()),
                     **{f"C_{LAB[i]}_{LAB[j]}": int(C[i, j]) for i in range(3) for j in range(3)}})
        for i, l in enumerate(LAB):
            per.append({"model_id": mid, "class": l, "precision": pr[i], "recall": rc[i], "F1": f1[i], "support": int(sup[i])})
        fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4))
        for a_, M, title, fmt in ((ax[0], C, "Counts", "d"), (ax[1], rn, "Row-normalised (recall)", ".2f")):
            im = a_.imshow(M if fmt == ".2f" else C / C.sum(), cmap="Blues", vmin=0, vmax=1 if fmt == ".2f" else (C / C.sum()).max())
            for i in range(3):
                for j in range(3):
                    v = M[i, j]
                    a_.text(j, i, format(v, fmt), ha="center", va="center", fontsize=8,
                            color="white" if (rn[i, j] if fmt == ".2f" else C[i, j] / C.sum()) > 0.5 * (1 if fmt == ".2f" else (C / C.sum()).max()) else "black")
            a_.set_xticks(range(3)); a_.set_yticks(range(3)); a_.set_xticklabels(LAB, fontsize=8); a_.set_yticklabels(LAB, fontsize=8)
            a_.set_xlabel("Predicted demand level", fontsize=8); a_.set_ylabel("Actual demand level", fontsize=8); a_.set_title(title, fontsize=9)
        fig.suptitle(f"{mid} - {NAME[mid]}  |  accuracy {acc:.3f}, macro-F1 {mf:.3f}", fontsize=9)
        fig.tight_layout(); fig.savefig(O / f"heatmaps/{mid}_confusion_matrix.png", dpi=130); plt.close(fig)
    R = pd.DataFrame(rows).sort_values("macro_F1", ascending=False)
    R.to_csv(O / "classification_metrics_summary.csv", index=False)
    pd.DataFrame(per).to_csv(O / "classification_metrics_per_class.csv", index=False)
    print(info); print(R[["model_id", "classification_accuracy", "macro_F1", "weighted_F1", "low_predicted_as_medium_or_high",
                         "high_predicted_as_low_or_medium"]].round(4).to_string())


if __name__ == "__main__":
    main()
