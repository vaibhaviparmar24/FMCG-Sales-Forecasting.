"""Phase 22 - LightGBM-median fold models for any feature set (validation only; per fold k: labels <= T_k,
early stopping on fold k, forecasts for fold-k origins with targets <= T_k + 12)."""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models import common as cm
from src.p22.common import FC, FOLDS, P

PARAMS = json.load(open(cm.ROOT / "models/M2_store_category_P21_L1/params.json"))
PARAMS.pop("num_boost_round")
_X = {}


def base_X():
    if not _X:
        from src.features.assemble import categorical_columns, feature_columns
        from src.models.m2_lightgbm import build
        X = build()
        _X["X"] = X
        _X["cols"] = [c for c in feature_columns(X) if c != "sid"]
        _X["cats"] = [c for c in categorical_columns(X) if c in _X["cols"]]
    return _X["X"], _X["cols"], _X["cats"]


def fit_fold(X, cols, cats, k, rows=None, params=None):
    T, o0, o1 = FOLDS[k]
    p = params or PARAMS
    sel = np.ones(len(X), bool) if rows is None else rows
    tr = X.eval_mask & (X.target_week <= T) & sel
    va = X.eval_mask & X.origin.between(o0, o1) & (X.target_week <= T + 12) & sel
    assert X.loc[tr, "target_week"].max() <= T and X.loc[va, "target_week"].max() <= T + 12 <= 125   # chronology / leakage
    allv = X[X.origin.between(o0, o1) & (X.target_week <= T + 12) & sel]
    m = lgb.train(p, lgb.Dataset(X.loc[tr, cols], X.loc[tr, "y_target"], categorical_feature=cats),
                  5000, valid_sets=[lgb.Dataset(X.loc[va, cols], X.loc[va, "y_target"], categorical_feature=cats)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    V = allv[["sid", "origin"]].assign(h=allv.horizon.to_numpy(), yhat=m.predict(allv[cols], num_iteration=m.best_iteration).clip(0))
    return V, int(m.best_iteration), m
