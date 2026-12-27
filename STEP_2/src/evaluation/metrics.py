"""Evaluation harness (frozen methodology 3.2, 3.6, 9.1). One scored table, one metric function, identical rows.

Views: set B (origins 125-144, h 1-12), horizon buckets 1-4 / 5-8 / 9-12, fixed origin 125 (h 1-12),
set B1 (origins 125-155, h = 1). Mask: rows whose target is a missing class are excluded for every model alike;
S2 adds item_coverage >= 0.9 of the target store-week.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src.models import common as cm
from src.utils.config import ROOT


@lru_cache(maxsize=4)
def truth(level: str = "store_category") -> pd.DataFrame:
    D = cm.load_level(level)
    rows = []
    for t0 in cm.TEST_ORIGINS:
        for h in range(1, min(cm.H, cm.N_WEEKS - t0) + 1):
            rows.append(pd.DataFrame({"sid": np.arange(len(D["Y"])), "origin": t0, "h": h, "target_week": t0 + h,
                                      "y": D["Y"][:, t0 + h - 1]}))
    T = pd.concat(rows, ignore_index=True)
    T["mask"] = T.y.notna()
    k = D["keys"].reset_index(drop=True)
    for c in ("store_id", "category_id", "store_type", "store_state"):
        T[c] = k[c].to_numpy()[T.sid]
    if level == "store_category":
        sw = pd.read_parquet(ROOT / "data/processed/store_week.parquet", columns=["store_id", "week", "item_coverage"])
        sw["store_id"] = sw.store_id.astype(str)
        T = T.merge(sw.rename(columns={"week": "target_week"}), on=["store_id", "target_week"], how="left")
    else:
        T["item_coverage"] = np.nan
    # MASE scale: training-period (weeks 1-125) mean absolute one-week change over consecutive non-missing pairs
    Y = D["Y"][:, :cm.TRAIN_END]
    d = np.abs(np.diff(Y, axis=1))
    scale = np.where(np.isnan(d).all(1), np.nan, np.nanmean(np.where(np.isnan(d), np.nan, d), axis=1))
    T["mase_scale"] = scale[T.sid]
    T["bucket"] = pd.cut(T.h, [0, 4, 8, 12], labels=["h1-4", "h5-8", "h9-12"])
    return T


def scored(model: str, seed=0, variant: str = "E1", level: str = "store_category") -> pd.DataFrame:
    F = pd.read_parquet(ROOT / "outputs/forecasts" / level / variant / f"{model}__seed{seed}.parquet")
    T = truth(level)
    S = T.merge(F, on=["sid", "origin", "h"], how="left")
    S.attrs["complete"] = bool(S.yhat.notna().all())
    return S


def metrics(S: pd.DataFrame) -> dict:
    m = S[S["mask"]]
    e = m.yhat - m.y
    ae = e.abs()
    out = {"rows": len(m), "MAE": ae.mean(), "RMSE": float(np.sqrt((e ** 2).mean())), "WAPE": ae.sum() / m.y.sum(),
           "Bias": e.sum() / m.y.sum()}
    pos = m.y > 0
    out["MAPE_pos"] = float((ae[pos] / m.y[pos]).mean())
    out["MAPE_excluded_zero_share"] = float(1 - pos.mean())
    ser = m.assign(ae=ae).groupby("sid").agg(mae=("ae", "mean"), sc=("mase_scale", "first"))
    ok = ser.sc.notna() & (ser.sc > 0)
    out["MASE"] = float((ser.mae[ok] / ser.sc[ok]).mean())
    out["MASE_undefined_series"] = int((~ok).sum())
    out["MASE_undefined_rows_share"] = float(m.sid.isin(ser.index[~ok]).mean())
    if "q10" in m and m.q10.notna().all():
        for q, c in ((0.1, "q10"), (0.5, "yhat"), (0.9, "q90")):
            d = m.y - m[c]
            out[f"Pinball_{int(q * 100)}"] = float(np.maximum(q * d, (q - 1) * d).mean())
        out["Coverage80"] = float(((m.y >= m.q10) & (m.y <= m.q90)).mean())
    return out


def views(S: pd.DataFrame) -> dict[str, pd.DataFrame]:
    B = S[S.origin.between(125, 144)]
    return {"B": B, "B_h1-4": B[B.bucket == "h1-4"], "B_h5-8": B[B.bucket == "h5-8"], "B_h9-12": B[B.bucket == "h9-12"],
            "fixed_origin_125": S[S.origin == 125], "B1": S[S.h == 1],
            "B_S2_coverage>=0.9": B[B.item_coverage >= 0.9] if B.item_coverage.notna().any() else B.iloc[:0]}


def all_metrics(model: str, seed=0, variant="E1", level="store_category") -> pd.DataFrame:
    S = scored(model, seed, variant, level)
    rows = []
    for v, d in views(S).items():
        if len(d):
            rows.append({"model": model, "seed": seed, "variant": variant, "level": level, "view": v,
                         "complete": S.attrs["complete"], **metrics(d)})
    return pd.DataFrame(rows)
