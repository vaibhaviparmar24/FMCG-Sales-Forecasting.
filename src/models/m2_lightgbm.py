"""M2 - LightGBM, one global direct multi-horizon model (frozen 5, 4, 3.1; horizon is a feature; Tweedie objective).

Training rows: origins 13-124 (every lag/rolling feature has a full window), target week <= fit end, non-missing
target class. Number of boosting rounds: early stopping (100 rounds) on validation fold 3 (model trained on target
weeks <= 113, validated on origins 113-124 / targets 114-125); the final model is refitted on all target weeks
<= 125 with that number of rounds and then frozen. Test forecasts for origins 125-155 (set O).
Variants: --drop price|promotion|external (A3-A5), --start 46 (S1), --level product (S3).
Run: python -m src.models.m2_lightgbm [--drop promotion] [--start 46] [--level product]
"""
from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.assemble import assemble_direct, categorical_columns, feature_columns, load_features
from src.models import common as cm

PARAMS = {"objective": "tweedie", "tweedie_variance_power": 1.5, "learning_rate": 0.05, "num_leaves": 63,
          "min_data_in_leaf": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
          "lambda_l2": 1.0, "verbose": -1, "num_threads": 2, "seed": 42, "deterministic": True}
DROP = {"price": cm.GROUPS["price"], "promotion": cm.GROUPS["promotion_L"] + cm.GROUPS["promotion_K"],
        "external": cm.GROUPS["external_L"] + cm.GROUPS["external_K"]}


def build(level="store_category", start=1):
    Fz = load_features(level=level)
    lo = max(13, start + 11)
    X = assemble_direct(Fz, range(lo, 156), range(1, 13), 156)
    if level == "store_category":
        sk = cm.load_level(level)["keys"][["store_id", "category_id", "sid"]]
        X = X.merge(sk.astype({"store_id": "category", "category_id": "category"}), on=["store_id", "category_id"], how="left")
    else:
        sk = cm.load_level(level)["keys"][["product_id", "sid"]]
        X["product_id"] = X.product_id.astype(str)
        X = X.merge(sk, on="product_id", how="left")
    return X


def run(level="store_category", drop=None, start=1, variant="E1", X=None, verbose=True):
    t = time.time()
    X = build(level, start) if X is None else X
    cols = [c for c in feature_columns(X) if c != "sid" and c not in (DROP.get(drop, []))]
    cats = [c for c in categorical_columns(X) if c in cols]
    tr = X.eval_mask & (X.origin <= 124)
    if start > 1:
        tr &= X.target_week >= start
    f3_tr = tr & (X.target_week <= 113)
    f3_va = X.eval_mask & X.origin.between(113, 124) & (X.target_week <= 125)
    d_tr = lgb.Dataset(X.loc[f3_tr, cols], X.loc[f3_tr, "y_target"], categorical_feature=cats, free_raw_data=False)
    d_va = lgb.Dataset(X.loc[f3_va, cols], X.loc[f3_va, "y_target"], categorical_feature=cats, reference=d_tr)
    m3 = lgb.train(PARAMS, d_tr, 3000, valid_sets=[d_va], callbacks=[lgb.early_stopping(100, verbose=False)])
    best = int(m3.best_iteration)
    final_tr = tr & (X.target_week <= 125)
    d_all = lgb.Dataset(X.loc[final_tr, cols], X.loc[final_tr, "y_target"], categorical_feature=cats)
    t_fit = time.time()
    model = lgb.train(PARAMS, d_all, best)
    t_fit = time.time() - t_fit
    te = X[X.origin.between(125, 155)].copy()
    t_inf = time.time()
    te["yhat_raw"] = model.predict(te[cols])
    t_inf = time.time() - t_inf
    te["yhat"] = te.yhat_raw.clip(lower=0)
    F = te.rename(columns={"horizon": "h"})[["sid", "origin", "h", "yhat", "yhat_raw"]]
    N = int(X.sid.nunique())
    assert cm.check_complete(F, N), "M2 output incomplete"
    name = "M2" + (f"_no_{drop}" if drop else "")
    cm.save_forecasts(F, name, 42, variant, level)
    p = cm.out("..", "models", f"{name}_{level}_{variant}", "model.txt")
    model.save_model(str(p))
    imp = pd.DataFrame({"feature": cols, "gain": model.feature_importance("gain"), "split": model.feature_importance("split")})
    imp.sort_values("gain", ascending=False).to_csv(cm.out("models", f"{name}_{level}_{variant}_importance.csv"), index=False)
    info = {"best_rounds": best, "fold3_valid_tweedie": float(m3.best_score["valid_0"]["tweedie"]), "n_features": len(cols),
            "train_rows": int(final_tr.sum()), "fit_seconds": t_fit, "inference_seconds": t_inf,
            "total_seconds": time.time() - t, "clipped_share": float((te.yhat_raw < 0).mean())}
    cm.log_run(f"{name}/{level}/{variant}", info)
    if verbose:
        print(name, level, variant, info)
    return model, F, info, X, cols


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--level", default="store_category"); a.add_argument("--drop", default=None)
    a.add_argument("--start", type=int, default=1); a.add_argument("--variant", default="E1")
    x = a.parse_args()
    run(x.level, x.drop, x.start, x.variant)
