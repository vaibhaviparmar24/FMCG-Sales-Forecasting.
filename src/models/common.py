"""Shared data layer for Phases 9-15 (frozen methodology 3.1-3.6, 4, 5).

Dense arrays for the primary level (1,400 store x category series) or the secondary level (200 products):
  Y    [N, 156]  target units; NaN = missing class (uncertain / insufficient support) or pre-activity (no row)
  PA   [N, 156]  pre-activity (no row)
  MI   [N, 156]  missing class (3.5)
  YF   [N, 156]  input-filled history (3.6): a missing week w gets the median of the series' last 4 non-missing weeks
                 before w (all <= w-1, so causal for every origin >= w); used for INPUTS only, never as a target
  L    [N, 156, nL] lagged-only features of week w (computed from data <= w, Phase 6)
  K    [156, nK]  known-future calendar / promotion-plan features of a target week (Phase 6)
  HOL  [N, 156]   store holiday flag of a target week
  CSI  [N, 156, 53] cat_seasonal_index at origin t0 for target week-of-year (data <= t0)
Week w is stored at column w-1 everywhere.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import ROOT, load_config

N_WEEKS = 156
H = 12
TRAIN_END = 125
FOLDS = [(89, (90, 101)), (101, (102, 113)), (113, (114, 125))]    # (train_end, validation target weeks)
TEST_ORIGINS = list(range(125, 156))                                # set O
B_ORIGINS = list(range(125, 145))                                   # balanced set B (h 1-12)
L_COLS = ["lag_1", "lag_2", "lag_4", "lag_8", "lag_12", "roll_mean_4", "roll_mean_8", "roll_mean_12", "roll_std_12",
          "volatility_12", "zero_flag", "zero_freq_12", "consec_zero", "demand_freq", "missing_flag", "store_units_lag1",
          "store_roll_mean_4", "store_active", "store_trend_12", "store_zero_pct_12", "cat_trend_12", "cat_volatility_12",
          "demand_freq_cat", "price_index", "price_stale_weeks", "prev_price_index", "price_pct_change",
          "promo_line_share", "mean_discount_per_unit", "temp_c", "rainfall_mm", "cpi_index", "trend_index"]
K_COLS = ["week_of_year", "month", "quarter", "year", "woy_sin", "woy_cos", "ramp_up", "n_promos_active", "n_pct_off",
          "n_flat_off", "n_bogo", "max_pct_discount", "max_flat_discount", "bogo_active"]
GROUPS = {  # feature groups used by ablations A3-A5 (methodology 4, group G)
    "price": ["price_index", "price_stale_weeks", "prev_price_index", "price_pct_change"],
    "promotion_L": ["promo_line_share", "mean_discount_per_unit"],
    "promotion_K": ["n_promos_active", "n_pct_off", "n_flat_off", "n_bogo", "max_pct_discount", "max_flat_discount",
                    "bogo_active"],
    "external_L": ["temp_c", "rainfall_mm", "cpi_index", "trend_index"],
    "external_K": ["is_holiday"],
}
STATIC = ["store_id", "category_id", "store_type", "store_state"]
SEEDS = [42, 123, 2025]


def out(*parts) -> Path:
    p = ROOT / "outputs" / Path(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def input_fill(Y: np.ndarray) -> np.ndarray:
    """3.6 input-fill: missing week -> median of the last 4 non-missing weeks before it (NaN if none)."""
    YF = Y.copy()
    for i in range(Y.shape[0]):
        hist = []
        for w in range(Y.shape[1]):
            v = Y[i, w]
            if np.isnan(v):
                YF[i, w] = np.median(hist[-4:]) if hist else np.nan
            else:
                hist.append(v)
    return YF


def load_level(level: str = "store_category", cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    proc, feat, inter = (ROOT / cfg["paths"][k] for k in ("processed", "features", "interim"))
    if level == "store_category":
        p = pd.read_parquet(proc / "panel_store_category.parquet", columns=["store_id", "category_id", "week", "y", "zclass"])
        p["store_id"], p["category_id"] = p.store_id.astype(str), p.category_id.astype(str)
        keys = p[["store_id", "category_id"]].drop_duplicates().sort_values(["store_id", "category_id"]).reset_index(drop=True)
        kcols = ["store_id", "category_id"]
        Lt = pd.read_parquet(feat / "L_store_category.parquet")
    else:
        p = pd.read_parquet(proc / "panel_product.parquet", columns=["product_id", "week", "y", "zclass"])
        p["product_id"] = p.product_id.astype(str)
        keys = p[["product_id"]].drop_duplicates().sort_values("product_id").reset_index(drop=True)
        dp = pd.read_parquet(inter / "dim_product.parquet")[["product_id", "category_id"]].astype(str)
        keys = keys.merge(dp, on="product_id", how="left")
        kcols = ["product_id"]
        Lt = pd.read_parquet(feat / "L_product.parquet")
    keys["sid"] = np.arange(len(keys))
    N = len(keys)
    p = p.merge(keys[kcols + ["sid"]], on=kcols)
    r, c = p.sid.to_numpy(), p.week.to_numpy().astype(int) - 1
    Y = np.full((N, N_WEEKS), np.nan)
    Y[r, c] = p.y.to_numpy(dtype=float)
    PA = np.ones((N, N_WEEKS), bool)
    PA[r, c] = False
    MI = np.zeros((N, N_WEEKS), bool)
    MI[r, c] = p.y.isna().to_numpy()
    for col in kcols:
        Lt[col] = Lt[col].astype(str)
    Lt = Lt.merge(keys[kcols + ["sid"]], on=kcols)
    lcols = [c for c in L_COLS if c in Lt.columns]
    L = np.full((N, N_WEEKS, len(lcols)), np.nan, dtype=np.float32)
    L[Lt.sid.to_numpy(), Lt.week.to_numpy().astype(int) - 1] = Lt[lcols].to_numpy(dtype=np.float32)
    Kt = pd.read_parquet(feat / "K_calendar.parquet").sort_values("week")
    K = Kt[K_COLS].to_numpy(dtype=np.float32)
    woy = Kt.week_of_year.to_numpy().astype(int)
    HOL = np.zeros((N, N_WEEKS), np.float32)
    csi = pd.read_parquet(feat / "cat_seasonal_index.parquet")
    cats = sorted(keys.category_id.unique())
    cpos = {c: i for i, c in enumerate(cats)}
    CSI_cat = np.full((len(cats), N_WEEKS, 54), np.nan, dtype=np.float32)
    CSI_cat[csi.category_id.astype(str).map(cpos).to_numpy(), csi.origin.to_numpy().astype(int) - 1,
            csi.week_of_year.to_numpy().astype(int)] = csi.cat_seasonal_index.to_numpy(dtype=np.float32)
    if level == "store_category":
        hol = pd.read_parquet(feat / "K_store_holiday.parquet").astype({"store_id": str})
        st = {s: i for i, s in enumerate(sorted(keys.store_id.unique()))}
        Hs = np.zeros((len(st), N_WEEKS), np.float32)
        Hs[hol.store_id.map(st).to_numpy(), hol.week.to_numpy().astype(int) - 1] = hol.is_holiday.astype(float).to_numpy()
        HOL = Hs[keys.store_id.map(st).to_numpy()]
        ds = pd.read_parquet(inter / "dim_store.parquet").astype(str)
        keys = keys.merge(ds[["store_id", "store_type", "store_state"]], on="store_id", how="left")
    else:
        hol = pd.read_parquet(feat / "K_product_holiday.parquet").sort_values("week")   # chain share of stores (D14)
        HOL[:, hol.week.to_numpy().astype(int) - 1] = hol.holiday_share_stores.to_numpy(dtype=np.float32)[None, :]
        keys["store_id"], keys["store_type"], keys["store_state"] = "ALL", "ALL", "ALL"
    s = (~PA).argmax(axis=1) + 1                               # first active week (1-based)
    statics = {}
    for col in STATIC:
        u = sorted(keys[col].astype(str).unique())
        statics[col] = keys[col].astype(str).map({v: i for i, v in enumerate(u)}).to_numpy()
    return {"level": level, "keys": keys, "Y": Y, "PA": PA, "MI": MI, "YF": input_fill(Y), "L": L, "lcols": lcols,
            "K": K, "kcols": list(K_COLS), "woy": woy, "HOL": HOL, "CSI_cat": CSI_cat,
            "cat_idx": keys.category_id.map(cpos).to_numpy(), "s": s, "static": statics,
            "static_card": {k: int(v.max()) + 1 for k, v in statics.items()}}


def csi_for(D: dict, sids: np.ndarray, t0: np.ndarray, h: np.ndarray) -> np.ndarray:
    """cat_seasonal_index computed at origin t0 for the target week t0+h (K-class, data <= t0)."""
    tw = np.minimum(t0 + h, N_WEEKS)
    return D["CSI_cat"][D["cat_idx"][sids], t0 - 1, D["woy"][tw - 1]]


# ------------------------------------------------------------------------------------------------ forecast store
def save_forecasts(df: pd.DataFrame, model: str, seed: int | str = 0, variant: str = "E1", level: str = "store_category"):
    """Long forecast table: sid, origin, h, yhat (+ q10, q90). One file per model / seed / experiment variant."""
    need = {"sid", "origin", "h", "yhat"}
    assert need <= set(df.columns), df.columns
    import os
    if os.environ.get("SMOKE"):
        variant = "smoke_" + variant
    p = out("forecasts", level, variant, f"{model}__seed{seed}.parquet")
    df.to_parquet(p, index=False)
    return p


def check_complete(df: pd.DataFrame, N: int, origins=TEST_ORIGINS) -> bool:
    """3.6 output completeness: every (series, origin, h) with t0+h <= 156."""
    exp = sum(min(H, N_WEEKS - o) for o in origins) * N
    sub = df[df.origin.isin(origins)]
    return len(sub) == exp and sub.yhat.notna().all() and not sub.duplicated(["sid", "origin", "h"]).any()


def log_run(name: str, info: dict):
    import os
    p = out("logs", "smoke_runs.jsonl" if os.environ.get("SMOKE") else "runs.jsonl")
    with open(p, "a") as f:
        f.write(json.dumps({"run": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **info}, default=str) + "\n")


def verify_approved() -> str:
    """Approved Phase 5-8 outputs, frozen methodology and raw data must verify (run before and after every phase)."""
    cmds = [("sha256sum -c --quiet docs/approved/approved_outputs_phase5_7.sha256", ROOT),
            ("sha256sum -c --quiet docs/approved/approved_outputs_phase8.sha256", ROOT),
            ("sha256sum -c --quiet docs/Methodology_v5_FROZEN.sha256", ROOT),
            ("sha256sum -c --quiet ../raw_checksums.sha256", ROOT / "data" / "raw")]
    res = [subprocess.run(c, shell=True, cwd=d, capture_output=True).returncode == 0 for c, d in cmds]
    if not all(res):
        raise RuntimeError(f"approved checksum verification FAILED: {res}")
    return "approved 82 + 33 files, methodology, raw 14: OK"
