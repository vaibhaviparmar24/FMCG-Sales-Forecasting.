"""Phase 6 - three-origin leakage test (frozen methodology 4, V5-C1).

For each origin t0 in {60 (training), 110 (validation fold 2), 140 (test)}:
  Method 1 - TRUNCATION: rebuild every feature from data cut at week t0 (nothing after t0 exists).
  Method 2 - FUTURE POISONING: keep all rows but overwrite every observation after t0 with random
             values (sales, classes, orders, item lines, prices, weather, CPI, trend index).
  In both cases every L feature for weeks <= t0 and every cat_seasonal_index for origins <= t0 must be
  IDENTICAL to the full-data build. K features (calendar, promotion plan, holidays) must be identical
  whatever the sales data is. A direct-table check confirms rows assembled for origin t0 do not change.
Also reported (disclosure, not a pass/fail item): how many past zero/missing labels would change if
q were estimated only from weeks <= t0 (the frozen rule estimates q once from training weeks 1-125).

Writes outputs/features/leakage_test_results.csv and label_dependence_diagnostic.csv.
Run from the project root:   python -m src.features.leakage_test
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.build_panels import estimate_q
from src.features.assemble import assemble_direct
from src.features.build_features import build_all, load_inputs, truncate
from src.utils.config import ROOT, load_config

ORIGINS = {60: "training (early)", 110: "validation fold 2", 140: "test"}
KEYS = {"L_store_category": ["store_id", "category_id", "week"], "L_product": ["product_id", "week"],
        "cat_seasonal_index": ["category_id", "origin", "week_of_year"]}


def _set(df: pd.DataFrame, mask, col: str, values) -> None:
    """Assign values to df.loc[mask, col], cast to the column's own dtype (pandas 3 is strict)."""
    df.loc[mask, col] = pd.Series(values, index=df.index[mask]).astype(df[col].dtype)


def poison(data: dict, t0: int, seed: int = 7) -> dict:
    """Overwrite every observation after week t0 with random values (planned info kept)."""
    rng = np.random.default_rng(seed + t0)
    out = {k: v.copy() for k, v in data.items()}
    for k in ("sc", "pw"):
        f = out[k].week > t0
        _set(out[k], f, "y_obs", rng.integers(0, 500, f.sum()))
        _set(out[k], f, "y", np.where(rng.random(f.sum()) < .3, np.nan, rng.integers(0, 500, f.sum())))
        _set(out[k], f, "zclass", rng.integers(0, 6, f.sum()))
    f = out["sw"].week > t0
    _set(out["sw"], f, "units_observed", rng.integers(0, 1000, f.sum()))
    _set(out["sw"], f, "orders", rng.integers(0, 50, f.sum()))
    f = out["lines"].week > t0
    _set(out["lines"], f, "quantity", rng.integers(1, 40, f.sum()))
    _set(out["lines"], f, "item_discount", rng.random(f.sum()) * 900)
    _set(out["lines"], f, "has_promo", rng.random(f.sum()) < .9)
    f = out["price"].effective_week > t0
    _set(out["price"], f, "unit_price", rng.random(f.sum()) * 9000 + 1)
    extra = out["price"].sample(50, random_state=1).assign(effective_week=t0 + 1, unit_price=12345.0)
    out["price"] = pd.concat([out["price"], extra], ignore_index=True)
    f = out["ext"].week > t0
    for c in ("temp_c", "rainfall_mm", "trend_index", "cpi_index"):
        _set(out["ext"], f, c, rng.random(f.sum()) * 1000)
    return out


def compare(full: pd.DataFrame, test: pd.DataFrame, keys: list[str], rows_filter) -> dict:
    a = full[rows_filter(full)].sort_values(keys).reset_index(drop=True)
    b = test[rows_filter(test)].sort_values(keys).reset_index(drop=True)
    if len(a) != len(b) or not (a[keys].astype(str).to_numpy() == b[keys].astype(str).to_numpy()).all():
        return {"rows_compared": len(a), "rows_other": len(b), "cells_different": -1, "max_abs_diff": np.nan, "identical": False}
    diff, mad = 0, 0.0
    for c in a.columns:
        if c in keys:
            continue
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            same = (xv == yv) | (np.isnan(xv) & np.isnan(yv))
            if (~same).any():
                mad = max(mad, float(np.nanmax(np.abs(xv - yv)[~same])) if np.isfinite(xv[~same] - yv[~same]).any() else np.inf)
        else:
            same = (x.astype(str).to_numpy() == y.astype(str).to_numpy())
        diff += int((~same).sum())
    return {"rows_compared": len(a), "rows_other": len(b), "cells_different": diff, "max_abs_diff": mad, "identical": diff == 0}


def run(cfg: dict | None = None, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = cfg or load_config()
    data = load_inputs(cfg)
    full = build_all(cfg, data, save=False, verbose=False)
    rows = []
    for t0, role in ORIGINS.items():
        for method, d in (("truncation", truncate(data, t0)), ("future poisoning", poison(data, t0))):
            res = build_all(cfg, d, save=False, verbose=False)
            for tab, keys in KEYS.items():
                filt = (lambda df, t0=t0: df.origin <= t0) if tab == "cat_seasonal_index" else (lambda df, t0=t0: df.week <= t0)
                r = compare(full[tab], res[tab], keys, filt)
                rows.append({"origin": t0, "role": role, "method": method, "table": tab,
                             "n_feature_columns": full[tab].shape[1] - len(keys), **r})
            # K tables: must not depend on sales/price/weather at all (poisoning keeps the calendar + promo plan)
            if method == "future poisoning":
                for tab, keys in (("K_calendar", ["week"]), ("K_store_holiday", ["store_id", "week"]), ("K_product_holiday", ["week"])):
                    r = compare(full[tab], res[tab], keys, lambda df: df.week > 0)
                    rows.append({"origin": t0, "role": role, "method": method, "table": tab + " (all target weeks)",
                                 "n_feature_columns": full[tab].shape[1] - len(keys), **r})
                # direct rows for origin t0: L at t0 + K at t0+h + seasonal index at t0 (targets excluded)
                Ff = {"K": full["K_calendar"], "csi": full["cat_seasonal_index"], "L": full["L_store_category"],
                      "hol": full["K_store_holiday"], "panel": data["sc"][["store_id", "category_id", "week", "y", "zclass"]],
                      "level": "store_category"}
                Fp = dict(Ff, L=res["L_store_category"], csi=res["cat_seasonal_index"])
                A = assemble_direct(Ff, [t0]).drop(columns=["y_target", "zclass_target", "eval_mask"])
                B = assemble_direct(Fp, [t0]).drop(columns=["y_target", "zclass_target", "eval_mask"])
                r = compare(A, B, ["store_id", "category_id", "origin", "horizon"], lambda df: df.origin == t0)
                from src.features.assemble import feature_columns
                n_inputs = len(feature_columns(A.assign(y_target=0, zclass_target=0, eval_mask=True)))
                rows.append({"origin": t0, "role": role, "method": method,
                             "table": f"direct rows, h=1..12 ({n_inputs} inputs: store_id, category_id, horizon as row keys; rest as values)",
                             "n_feature_columns": n_inputs, **r})
            if verbose:
                ok = all(x["identical"] for x in rows if x["origin"] == t0 and x["method"] == method)
                print(f"origin {t0:>3} ({role:<17}) {method:<16}: {'PASS' if ok else 'FAIL'}")
    res_df = pd.DataFrame(rows)
    res_df["status"] = np.where(res_df.identical, "PASS", "FAIL")

    # NEGATIVE CONTROL: a deliberately leaky feature (centred 5-week mean uses weeks t+1, t+2).
    # The test must DETECT it (cells differ) - this shows the test has the power to catch leakage.
    ctrl = []
    for t0, role in ORIGINS.items():
        def leaky(sc):
            s = sc.sort_values(["store_id", "category_id", "week"]).copy()
            s["leaky_centred_mean_5"] = s.groupby(["store_id", "category_id"]).y.transform(
                lambda x: x.rolling(5, center=True, min_periods=1).mean())
            return s[["store_id", "category_id", "week", "leaky_centred_mean_5"]]
        r = compare(leaky(data["sc"]), leaky(poison(data, t0)["sc"]), ["store_id", "category_id", "week"],
                    lambda df, t0=t0: df.week <= t0)
        ctrl.append({"origin": t0, "role": role, "method": "negative control (leaky centred mean)",
                     "table": "deliberately leaky feature", "n_feature_columns": 1, **r,
                     "status": "DETECTED (expected)" if not r["identical"] else "NOT DETECTED (test too weak)"})
    res_df = pd.concat([res_df, pd.DataFrame(ctrl)], ignore_index=True)
    if verbose:
        for c in ctrl:
            print(f"negative control at origin {c['origin']}: {c['cells_different']} leaky cells -> {c['status']}")

    # disclosure: dependence of past labels on the training-period q (frozen rule 3.5)
    P, I = ROOT / cfg["paths"]["processed"], ROOT / cfg["paths"]["interim"]
    o, lines = pd.read_parquet(I / "orders.parquet"), pd.read_parquet(I / "order_lines.parquet")
    sc = pd.read_parquet(P / "panel_store_category.parquet", columns=["store_id", "category_id", "week", "y_obs", "zclass", "k_missing_item_orders"])
    sc["store_id"], sc["category_id"] = sc.store_id.astype(str), sc.category_id.astype(str)
    zr, diag = cfg["zero_rules"], []
    for t0, role in ORIGINS.items():
        hi = min(t0, cfg["calendar"]["train_weeks"][1])
        q = estimate_q(o, lines, "category_id", sorted(o.store_id.unique()), sorted(lines.category_id.unique()), cfg, (1, hi))
        z = sc[(sc.week <= t0) & (sc.y_obs == 0) & (sc.zclass != 5)].merge(q[["store_id", "category_id", "q_upper", "N_s"]],
                                                                           on=["store_id", "category_id"])
        P_abs = (1 - z.q_upper) ** z.k_missing_item_orders
        alt = np.where(z.N_s < zr["min_store_support_orders"], 4,
                       np.where((z.k_missing_item_orders == 0) | (P_abs >= zr["p_absent_threshold"]), 2, 3))
        alt_missing, frozen_missing = np.isin(alt, (3, 4)), z.zclass.isin((3, 4)).to_numpy()
        diag.append({"origin": t0, "role": role, "q_estimated_from_weeks": f"1-{hi}",
                     "zero_cells_up_to_origin": len(z), "missing_under_frozen_q": int(frozen_missing.sum()),
                     "missing_if_q_from_weeks_le_origin": int(alt_missing.sum()),
                     "cells_whose_missing_status_differs": int((alt_missing != frozen_missing).sum()),
                     "share_of_rows_up_to_origin_pct": round(100 * (alt_missing != frozen_missing).sum() /
                                                             int((sc.week <= t0).sum()), 4)})
    diag_df = pd.DataFrame(diag)
    out = ROOT / cfg["paths"]["outputs"] / "features"
    out.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out / "leakage_test_results.csv", index=False)
    diag_df.to_csv(out / "label_dependence_diagnostic.csv", index=False)
    if verbose:
        print(f"\nLeakage test: {(res_df.status == 'PASS').sum()} passed, {(res_df.status == 'FAIL').sum()} failed; "
              f"negative controls detected: {(res_df.status == 'DETECTED (expected)').sum()} of {len(ORIGINS)}")
        print(diag_df.to_string(index=False))
    return res_df, diag_df


if __name__ == "__main__":
    run()
