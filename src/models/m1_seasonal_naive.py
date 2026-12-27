"""M1 - seasonal naive (frozen 5, 5.4, 3.6) and the 4-week moving-average reference floor. No training.

  y_hat(t0+h) = y(t0+h-52). If that week is missing: mean of the non-missing values among lags 51-53 relative to
  the target week; if none: the input-fill value (median of the last 4 non-missing weeks <= t0). Logged.
  MA4 reference: mean of the last 4 non-missing weeks <= t0.
Run: python -m src.models.m1_seasonal_naive [--level product] [--start 46]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.models import common as cm


def run(level="store_category", start=1, variant="E1", origins=cm.TEST_ORIGINS):
    D = cm.load_level(level)
    Y = D["Y"].copy()
    if start > 1:
        Y[:, :start - 1] = np.nan                              # S1: history before `start` invisible
    rows, ma, fb = [], [], {"lag52": 0, "lags51_53": 0, "input_fill": 0, "none": 0}
    for t0 in origins:
        hist = Y[:, :t0]
        last4 = np.array([np.nan if np.isnan(r).all() else np.mean(r[~np.isnan(r)][-4:]) for r in hist])
        med4 = np.array([np.nan if np.isnan(r).all() else np.median(r[~np.isnan(r)][-4:]) for r in hist])
        for h in range(1, min(cm.H, cm.N_WEEKS - t0) + 1):
            tw = t0 + h
            v = Y[:, tw - 52 - 1] if tw - 52 >= 1 else np.full(len(Y), np.nan)
            alt = np.nanmean(np.stack([Y[:, tw - k - 1] if tw - k >= 1 else np.full(len(Y), np.nan) for k in (51, 52, 53)]), 0)
            yhat = np.where(~np.isnan(v), v, np.where(~np.isnan(alt), alt, med4))
            fb["lag52"] += int((~np.isnan(v)).sum())
            fb["lags51_53"] += int((np.isnan(v) & ~np.isnan(alt)).sum())
            fb["input_fill"] += int((np.isnan(v) & np.isnan(alt) & ~np.isnan(med4)).sum())
            fb["none"] += int(np.isnan(yhat).sum())
            rows.append(pd.DataFrame({"sid": np.arange(len(Y)), "origin": t0, "h": h, "yhat": np.nan_to_num(yhat)}))
            ma.append(pd.DataFrame({"sid": np.arange(len(Y)), "origin": t0, "h": h, "yhat": np.nan_to_num(last4)}))
    F, M = pd.concat(rows, ignore_index=True), pd.concat(ma, ignore_index=True)
    assert cm.check_complete(F, len(Y), origins)
    cm.save_forecasts(F, "M1", 0, variant, level)
    cm.save_forecasts(M, "M1_MA4ref", 0, variant, level)
    cm.log_run(f"M1/{level}/{variant}", {"fallbacks": fb, "rows": len(F)})
    return F, fb


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--level", default="store_category"); a.add_argument("--start", type=int, default=1)
    a.add_argument("--variant", default="E1")
    x = a.parse_args()
    print(run(x.level, x.start, x.variant)[1])
