"""Phase 22 (D34) shared helpers. Validation-only: any access to actuals is guarded to target weeks <= 125."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from src.models import common as cm

P = cm.ROOT / "outputs" / "p22"
P.mkdir(parents=True, exist_ok=True)
FC = cm.ROOT / "outputs" / "forecasts" / "store_category"
VAL_LAST = 125
FOLDS = {1: (89, 89, 100), 2: (101, 101, 112), 3: (113, 113, 124)}     # fold: (train label end T, first origin, last origin)
SEEDS = cm.SEEDS


def _log_run(name, info):
    with open(P / "runs_p22.jsonl", "a") as f:
        f.write(json.dumps({"run": name, "time": dt.datetime.now().isoformat(timespec="seconds"), **info}, default=float) + "\n")


cm.log_run = _log_run                                         # keep outputs/logs/runs.jsonl unchanged


def log(step, info):
    with open(P / "experiment_log.jsonl", "a") as f:
        f.write(json.dumps({"step": step, "time": dt.datetime.now().isoformat(timespec="seconds"), **info}, default=float) + "\n")
    print(step, json.dumps(info, default=float)[:1200], flush=True)


_D = {}


def D():
    if not _D:
        _D.update(cm.load_level())
    return _D


def truth(sid, week):
    week = np.asarray(week)
    assert week.max() <= VAL_LAST, f"leakage guard: target week {week.max()} > {VAL_LAST} (final test weeks are not used in P22)"
    return D()["Y"][np.asarray(sid), week - 1]


def fold_frame(F: pd.DataFrame, k: int) -> pd.DataFrame:
    """Rows of fold k: origins in the fold, targets within the fold window (no overlap between folds)."""
    T, o0, o1 = FOLDS[k]
    F = F[F.origin.between(o0, o1) & (F.origin + F.h <= T + 12)].copy()
    F["fold"] = k
    return F


def attach(F: pd.DataFrame) -> pd.DataFrame:
    """Add actuals (guarded), store, category, target week; keep non-missing actuals (common mask for every candidate)."""
    F = F.copy()
    F["target_week"] = F.origin + F.h
    F["y"] = truth(F.sid.to_numpy(), F.target_week.to_numpy())
    k = D()["keys"].set_index("sid")
    F["store_id"] = k.store_id.astype(str).reindex(F.sid).to_numpy()
    F["category_id"] = k.category_id.astype(str).reindex(F.sid).to_numpy()
    return F[F.y.notna()]


_SCALE = {}


def mase_scale():
    if not _SCALE:
        Y = D()["Y"][:, :cm.TRAIN_END]
        d = np.abs(np.diff(Y, axis=1))
        _SCALE["s"] = np.where(np.isnan(d).all(1), np.nan, np.nanmean(np.where(np.isnan(d), np.nan, d), axis=1))
    return _SCALE["s"]


def metrics(F: pd.DataFrame, col="yhat") -> dict:
    e = F[col].to_numpy() - F.y.to_numpy()
    ae = np.abs(e)
    y = F.y.to_numpy()
    pos = y > 0
    ser = pd.DataFrame({"sid": F.sid.to_numpy(), "ae": ae}).groupby("sid").ae.mean()
    sc = mase_scale()[ser.index]
    ok = np.isfinite(sc) & (sc > 0)
    return {"n": len(F), "WAPE": ae.sum() / y.sum(), "MAE": ae.mean(), "RMSE": float(np.sqrt((e ** 2).mean())),
            "MASE": float((ser.to_numpy()[ok] / sc[ok]).mean()), "MAPE_pos": float((ae[pos] / y[pos]).mean()),
            "MAPE_zero_share_excluded": float(1 - pos.mean()), "Bias": e.sum() / y.sum()}


def series_profile(T_end: int) -> pd.DataFrame:
    """Per-series descriptors from weeks <= T_end only (observed values; missing never treated as zero)."""
    Y = D()["Y"][:, :T_end]
    rows = []
    for i, r in enumerate(Y):
        obs = r[~np.isnan(r)]
        first = np.argmax(r > 0) if (r > 0).any() else len(r)
        rr = r[first:]
        o2 = rr[~np.isnan(rr)]
        nz = o2[o2 > 0]
        adi = len(o2) / max(len(nz), 1)
        cv2 = (nz.var() / nz.mean() ** 2) if len(nz) > 1 else np.nan
        z = (o2 == 0).astype(int)
        runs, cur = [], 0
        for v in z:
            cur = cur + 1 if v else 0
            runs.append(cur)
        rows.append({"sid": i, "mean_units": o2.mean() if len(o2) else np.nan, "zero_share": (o2 == 0).mean() if len(o2) else np.nan,
                     "max_zero_run": max(runs) if runs else 0, "adi": adi, "cv2": cv2, "history_weeks": len(rr),
                     "missing_share": float(np.isnan(rr).mean()) if len(rr) else np.nan, "cv": np.sqrt(cv2) if cv2 == cv2 else np.nan})
    S = pd.DataFrame(rows)
    S["demand_class"] = np.select([(S.adi <= 1.32) & (S.cv2 <= .49), (S.adi <= 1.32) & (S.cv2 > .49), (S.adi > 1.32) & (S.cv2 <= .49)],
                                  ["smooth", "erratic", "intermittent"], "lumpy")
    S["volume_tercile"] = pd.qcut(S.mean_units, 3, labels=["low", "mid", "high"]).astype(str)
    return S


def group_table(F, by, col="yhat"):
    rows = []
    tot_ae = (F[col] - F.y).abs().sum()
    tot_y = F.y.sum()
    for g, d in F.groupby(by, observed=True):
        m = metrics(d, col)
        ae = (d[col] - d.y).abs().sum()
        rows.append({by if isinstance(by, str) else "group": g, **m, "actual_share": d.y.sum() / tot_y, "abs_error_share": ae / tot_ae,
                     "excess_error_units": ae - (tot_ae / tot_y) * d.y.sum(),
                     "over_forecast_share": float(((d[col] - d.y) > 0).mean())})
    return pd.DataFrame(rows)
