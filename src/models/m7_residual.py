"""M7 - M6 + LightGBM residual correction (frozen 5.3, C10).

Out-of-fold residuals e = y - y_hat_M6 come from the frozen validation-fold M6 models (fold k trained on weeks
<= o_k, forecasting origins o_k..o_k+11, targets <= 125). Corrector: LightGBM, L2 loss, inputs = features A-G at
the origin + h + y_hat_M6 (fixed configuration, no tuning - D23).
Retention (purged time split): train on fold 1-2 residuals with target weeks <= 113, evaluate on fold-3 residuals
(origins 113-124, targets 114-125); retained if WAPE drops by >= 1% relative. The final corrector is trained on all
out-of-fold residuals (targets <= 125). y_hat_M7 = max(0, y_hat_M6 + e_hat); quantiles shifted by e_hat.
Test results for M6 and M7 are reported either way. Run: python -m src.models.m7_residual --seed 42
"""
from __future__ import annotations

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.assemble import categorical_columns, feature_columns
from src.models import common as cm
from src.models.m2_lightgbm import build

PARAMS = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 200,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1,
          "num_threads": 2, "seed": 42, "deterministic": True}
ROUNDS = 300


def run(seed=42, X=None, variant="E1", level="store_category"):
    print(cm.verify_approved())
    X = build(level, 46 if variant == "S1" else 1) if X is None else X
    cols = ["h" if c == "horizon" else c for c in feature_columns(X) if c != "sid"]
    cats = [c for c in categorical_columns(X) if c in cols]
    import os
    sm = "smoke_" if os.environ.get("SMOKE") else ""
    O = pd.read_parquet(cm.ROOT / f"outputs/forecasts/{level}/{sm}{'oof' if variant == 'E1' else 'oof_' + variant}/M6_OOF__seed{seed}.parquet")
    T = pd.read_parquet(cm.ROOT / f"outputs/forecasts/{level}/{sm}{variant}/M6__seed{seed}.parquet")
    Xr = X.rename(columns={"horizon": "h"})
    A = O.merge(Xr, on=["sid", "origin", "h"], how="left")
    A = A[A.eval_mask].copy()
    A["m6"] = A.yhat
    A["e"] = A.y_target - A.m6
    feats = cols + ["m6"]
    tr = A[(A.fold < 3) & (A.target_week <= 113)]
    ev = A[A.fold == 3]
    c1 = lgb.train(PARAMS, lgb.Dataset(tr[feats], tr.e, categorical_feature=cats), ROUNDS)
    ev_m7 = (ev.m6 + c1.predict(ev[feats])).clip(lower=0)
    w6 = (ev.y_target - ev.m6).abs().sum() / ev.y_target.sum()
    w7 = (ev.y_target - ev_m7).abs().sum() / ev.y_target.sum()
    retained = bool((w6 - w7) / w6 >= 0.01)
    cf = lgb.train(PARAMS, lgb.Dataset(A[feats], A.e, categorical_feature=cats), ROUNDS)
    te = T.merge(Xr, on=["sid", "origin", "h"], how="left")
    te["m6"] = te.yhat
    ehat = cf.predict(te[feats])
    F = te[["sid", "origin", "h"]].copy()
    F["yhat_raw"] = te.m6 + ehat
    F["yhat"] = F.yhat_raw.clip(lower=0)
    F["q10"] = (te.q10 + ehat).clip(lower=0); F["q90"] = (te.q90 + ehat).clip(lower=0)
    F["e_hat"] = ehat
    assert cm.check_complete(F, int(X.sid.nunique()))
    cm.save_forecasts(F, "M7", seed, variant, level)
    cf.save_model(str(cm.out("..", "models", f"M7_corrector_{level}_{variant}_seed{seed}", "model.txt")))
    info = {"retention_fold3_wape_M6": w6, "retention_fold3_wape_M7": w7, "relative_gain": (w6 - w7) / w6,
            "retained": retained, "oof_rows": len(A), "retention_train_rows": len(tr), "retention_eval_rows": len(ev),
            "clipped_share": float((F.yhat_raw < 0).mean())}
    cm.log_run(f"M7/{level}/{variant}/seed{seed}", info)
    print("M7", seed, info)
    print(cm.verify_approved())
    return cf, F, info, A, feats


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--seed", type=int, default=42); a.add_argument("--variant", default="E1")
    a.add_argument("--level", default="store_category")
    x = a.parse_args(); run(x.seed, variant=x.variant, level=x.level)
