"""Phase 22 Step 3 - feature-group experiments with LightGBM-median on folds 1-3 (validation only).
Run: python -m src.p22.feature_experiments -> outputs/p22/features/*, forecasts P22_validation/LGB_<set>__seed42"""
import time

import numpy as np
import pandas as pd

from src.models import common as cm
from src.p22.common import FC, P, attach, fold_frame, log, metrics
from src.p22.features import GROUPS, feature_table, leakage_test
from src.p22.lgb_folds import base_X, fit_fold

O = P / "features"
O.mkdir(exist_ok=True)


def main():
    D = cm.load_level()
    L = leakage_test(D)
    L.to_csv(O / "feature_leakage_test.csv", index=False)
    assert L.iloc[:, 1:].all().all()
    X, cols, cats = base_X()
    Ft = feature_table(D, range(int(X.origin.min()), 156))
    X = X.merge(Ft, on=["sid", "origin"], how="left")
    assert len(X) == len(base_X()[0])
    sets = {"base_54": [], **{f"+{g}": v for g, v in GROUPS.items()}, "+ALL": sum(GROUPS.values(), [])}
    rows = []
    for name, extra in sets.items():
        Vs = []
        for k in (1, 2, 3):
            t = time.time()
            V, it, _ = fit_fold(X, cols + extra, cats, k)
            V = fold_frame(V, k)
            Vs.append(V)
            m = metrics(attach(V))
            rows.append({"feature_set": name, "fold": k, "rounds": it, "seconds": time.time() - t, **m})
            print(rows[-1], flush=True)
        out = pd.concat(Vs, ignore_index=True)
        p = FC / "P22_validation" / f"LGB_{name.replace('+', 'plus_')}__seed42.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(p, index=False)
    R = pd.DataFrame(rows)
    R.to_csv(O / "feature_experiments_by_fold.csv", index=False)
    W = R.pivot(index="feature_set", columns="fold", values="WAPE")
    W["mean"] = W.mean(1)
    b = W.loc["base_54"]
    W["delta_mean_vs_base"] = W["mean"] - b["mean"]
    W["folds_improved"] = (W[[1, 2, 3]] < b[[1, 2, 3]]).sum(1)
    W["fold3_improved"] = W[3] < b[3]
    W["retained_by_rule"] = (W.delta_mean_vs_base <= -0.002) & (W.folds_improved >= 2) & W.fold3_improved
    W.loc["base_54", "retained_by_rule"] = False
    W.reset_index().to_csv(O / "feature_experiments_summary.csv", index=False)
    # reproducibility: base fold 3 must equal Phase 21 M2-L1 validation forecasts
    a = pd.read_parquet(FC / "P22_validation" / "LGB_base_54__seed42.parquet").query("fold == 3")
    b21 = fold_frame(pd.read_parquet(FC / "P21_validation" / "M2_L1__seed42.parquet"), 3)
    j = a.merge(b21, on=["sid", "origin", "h"])
    log("feature_experiments", {"summary": W.round(5).reset_index().to_dict("records"),
                                "base_fold3_equals_P21_M2_L1_max_abs_diff": float((j.yhat_x - j.yhat_y).abs().max()),
                                "rows_compared": len(j), "leakage_test_all_pass": True})
    print(W.round(5))


if __name__ == "__main__":
    print(cm.verify_approved()); main(); print(cm.verify_approved())
