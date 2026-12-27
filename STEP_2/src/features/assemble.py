"""Phase 6 - assemble direct multi-horizon rows (series, origin t0, horizon h).

Each row = L features of the ORIGIN week t0 (data <= t0)
         + K features of the TARGET week t0+h (calendar, promotion plan, holiday)
         + cat_seasonal_index computed at origin t0 for the target's week-of-year
         + the target y(t0+h) and its class (labels only; never used as inputs).
This is the input format of LightGBM (M2) and the M7 corrector. Models are NOT trained here.

    from src.features.assemble import load_features, assemble_direct
    F = load_features(); rows = assemble_direct(F, origins=[125], horizons=range(1, 13))
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import ROOT, load_config

TARGET_COLS = ["target_week", "y_target", "zclass_target", "eval_mask"]
# Static categorical inputs (frozen methodology 4 group E / 5.2). Always pandas 'category' dtype with a FIXED,
# sorted category list taken from the dimension tables, so codes are identical in every split and origin.
# store_id is an input (frozen spec) and a categorical - never a number. product_id is not an input.
CATEGORICAL_INPUTS = ["store_id", "category_id", "store_type", "store_state", "brand"]
NON_INPUT_COLS = set(TARGET_COLS) | {"origin", "product_id"}


def load_features(cfg: dict | None = None, level: str = "store_category") -> dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    f, p = ROOT / cfg["paths"]["features"], ROOT / cfg["paths"]["processed"]
    out = {"K": pd.read_parquet(f / "K_calendar.parquet"), "csi": pd.read_parquet(f / "cat_seasonal_index.parquet")}
    if level == "store_category":
        out["L"] = pd.read_parquet(f / "L_store_category.parquet")
        out["hol"] = pd.read_parquet(f / "K_store_holiday.parquet")
        out["panel"] = pd.read_parquet(p / "panel_store_category.parquet", columns=["store_id", "category_id", "week", "y", "zclass"])
        out["panel"]["store_id"] = out["panel"].store_id.astype(str)
        out["panel"]["category_id"] = out["panel"].category_id.astype(str)
    else:
        out["L"] = pd.read_parquet(f / "L_product.parquet")
        out["hol"] = pd.read_parquet(f / "K_product_holiday.parquet")
        out["panel"] = pd.read_parquet(p / "panel_product.parquet", columns=["product_id", "week", "y", "zclass"])
    out["level"] = level
    I = ROOT / cfg["paths"]["interim"]
    st, pr = pd.read_parquet(I / "dim_store.parquet"), pd.read_parquet(I / "dim_product.parquet")
    out["categories"] = {"store_id": sorted(st.store_id), "category_id": sorted(pr.category_id.unique()),
                         "store_type": sorted(st.store_type.unique()), "store_state": sorted(st.store_state.unique()),
                         "brand": sorted(pr.brand.unique())}
    return out


def cast_categoricals(D: pd.DataFrame, categories: dict | None = None) -> pd.DataFrame:
    """Cast every static categorical input to 'category' dtype with a fixed category list."""
    for c in CATEGORICAL_INPUTS:
        if c in D.columns:
            cats = (categories or {}).get(c) or sorted(D[c].astype(str).unique())
            D[c] = pd.Categorical(D[c].astype(str), categories=cats)
            assert not D[c].isna().any(), f"unknown category in {c}"
    return D


def assemble_direct(F: dict, origins, horizons=range(1, 13), max_target_week: int = 156) -> pd.DataFrame:
    """Rows for every series x origin x horizon with t0 + h <= max_target_week."""
    keys = ["store_id", "category_id"] if F["level"] == "store_category" else ["product_id"]
    L = F["L"][F["L"].week.isin(list(origins))].rename(columns={"week": "origin"})
    parts = []
    for h in horizons:
        d = L.copy()
        d["horizon"] = h
        d["target_week"] = d.origin + h
        parts.append(d[d.target_week <= max_target_week])
    D = pd.concat(parts, ignore_index=True)
    K = F["K"].drop(columns=["week_start"]).rename(columns={"week": "target_week"})
    D = D.merge(K, on="target_week", how="left")
    hol = F["hol"].rename(columns={"week": "target_week"})
    D = D.merge(hol, on=(["store_id"] if "store_id" in hol else []) + ["target_week"], how="left")
    D = D.merge(F["csi"].rename(columns={"origin": "origin"}), on=["category_id", "origin", "week_of_year"], how="left")
    tgt = F["panel"].rename(columns={"week": "target_week", "y": "y_target", "zclass": "zclass_target"})
    D = D.merge(tgt, on=keys + ["target_week"], how="left")
    D["eval_mask"] = D.y_target.notna()           # common evaluation mask: missing classes excluded
    D = cast_categoricals(D, F.get("categories"))
    return D.sort_values(keys + ["origin", "horizon"]).reset_index(drop=True)


def feature_columns(D: pd.DataFrame) -> list[str]:
    """Model input columns = everything except origin, product_id, target and labels.
    store_id IS an input (static categorical, frozen methodology 4 group E and 5.2)."""
    return [c for c in D.columns if c not in NON_INPUT_COLS]


def categorical_columns(D: pd.DataFrame) -> list[str]:
    """Inputs that must be passed to models as categorical (LightGBM categorical_feature; TFT static categorical)."""
    return [c for c in feature_columns(D) if c in CATEGORICAL_INPUTS]
