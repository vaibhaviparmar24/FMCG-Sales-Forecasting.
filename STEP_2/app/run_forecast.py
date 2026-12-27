"""FMCG forecast workflow with the SAVED trained models (no retraining, no tuning, no test scoring).

What it does (Windows: windows\\3_run_forecast.bat):
  1. verifies the approved project checksums;
  2. loads the saved LightGBM-median model (models/M2_store_category_P21_L1/model.txt) and predicts every test-period
     origin 125-155 from the saved, leakage-tested features (inputs <= origin only);
  3. loads the saved PatchTST weights (models/M4_store_category_E1/final_seed<S>/final.pt) and forecasts the same origins;
  4. combines them into the selected configuration C4a with the FROZEN Phase 22 parameters
     (PatchTST weight per seed, volume-tercile factors 0.89 / 0.97 / 0.99, terciles from weeks <= 125);
  5. checks that the regenerated forecasts equal the saved forecasts, and writes them to results/forecast_run/.
Actual sales of weeks 126-156 are never read: the forecasts stay UNSCORED (reserved for genuinely new data).
Usage: python app/run_forecast.py [--seeds 42 123 2025] [--store ST0027 --category CAT001]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

HOME = Path(os.environ.get("FMCG_HOME", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(HOME))
os.chdir(HOME)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.models import common as cm  # noqa: E402

OUT = HOME / "results" / "forecast_run"
FC = HOME / "outputs" / "forecasts" / "store_category"
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def lightgbm_median():
    import lightgbm as lgb
    from src.features.assemble import feature_columns
    from src.models.m2_lightgbm import build
    t = time.time()
    X = build()
    cols = [c for c in feature_columns(X) if c != "sid"]
    m = lgb.Booster(model_file=str(HOME / "models/M2_store_category_P21_L1/model.txt"))
    te = X[X.origin.between(125, 155)]
    F = te[["sid", "origin"]].assign(h=te.horizon.to_numpy(), lgb=m.predict(te[cols], num_threads=2).clip(0))
    saved = pd.read_parquet(FC / "P21/M2_L1__seed42.parquet")
    j = F.merge(saved, on=["sid", "origin", "h"])
    d = float((j.lgb - j.yhat).abs().max())
    say(f"  LightGBM-median: {len(F):,} forecasts from the saved model in {time.time() - t:.0f}s; max |new - saved| = {d:.2e}")
    return F, d


def patchtst(seed, te, make):
    import torch
    from src.models import deep, plain_deep
    torch.set_num_threads(2)
    model = make()
    model.load_state_dict(torch.load(HOME / f"models/M4_store_category_E1/final_seed{seed}/final.pt", map_location="cpu", weights_only=True))
    F = plain_deep.finish(deep.forecast(model, te, None), None)[["sid", "origin", "h", "yhat"]].rename(columns={"yhat": "patchtst"})
    saved = pd.read_parquet(FC / f"E1/M4__seed{seed}.parquet")
    j = F.merge(saved, on=["sid", "origin", "h"])
    d = float((j.patchtst - j.yhat).abs().max())
    say(f"  PatchTST seed {seed}: {len(F):,} forecasts from the saved weights; max |new - saved| = {d:.2e}")
    return F, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--store", default="ST0027"); ap.add_argument("--category", default="CAT001")
    a = ap.parse_args()
    say(f"FMCG forecast workflow (saved models, no retraining)  {dt.datetime.now():%Y-%m-%d %H:%M}")
    say("Step 1/5 approved checksums:", cm.verify_approved())
    sel = json.load(open(HOME / "outputs/p22/selection_p22.json"))["final_configuration"]
    w_by_seed = {int(k): v for k, v in sel["w_patchtst_by_seed_fitted_on_folds_1_3"].items()}
    scales = sel["volume_tercile_scales_fitted_on_folds_1_3"]
    say("Step 2/5 LightGBM-median (saved model) ...")
    L, d_lgb = lightgbm_median()
    say("Step 3/5 PatchTST (saved weights) ...")
    from src.models import plain_deep
    D = cm.load_level()
    trA, vaA, trB, te, make, kw, lo = plain_deep.build(D, "M4", "E1", 1)
    from src.p22.common import series_profile
    terc = series_profile(125).set_index("sid").volume_tercile         # observed weeks <= 125 only
    keys = D["keys"][["sid", "store_id", "category_id"]].astype({"store_id": str, "category_id": str})
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"lightgbm_max_abs_diff_vs_saved": d_lgb, "seeds": {}}
    for s in a.seeds:
        P, d_p = patchtst(s, te, make)
        say(f"Step 4/5 C4a (frozen Phase 22 parameters) seed {s}: w_PatchTST = {w_by_seed[s]}, factors = {scales}")
        J = L.merge(P, on=["sid", "origin", "h"])
        J["volume_tercile"] = J.sid.map(terc)
        J["factor"] = J.volume_tercile.map(scales)
        J["C4a_forecast"] = (w_by_seed[s] * J.patchtst + (1 - w_by_seed[s]) * J.lgb) * J.factor
        frozen = pd.read_parquet(FC / f"P22_frozen_unscored/P22_C4a__seed{s}.parquet")
        jj = J.merge(frozen, on=["sid", "origin", "h"])
        d_c = float((jj.C4a_forecast - jj.yhat).abs().max())
        say(f"  C4a seed {s}: {len(J):,} forecasts; max |new - frozen| = {d_c:.2e}")
        J = J.merge(keys, on="sid")
        J["target_week"] = J.origin + J.h
        J["target_week_start"] = (pd.Timestamp("2023-02-26") + pd.to_timedelta((J.target_week - 1) * 7, unit="D")).dt.date
        cols = ["store_id", "category_id", "origin", "h", "target_week", "target_week_start", "lgb", "patchtst", "volume_tercile", "factor", "C4a_forecast"]
        J[cols].sort_values(["store_id", "category_id", "origin", "h"]).round(4).to_csv(OUT / f"C4a_test_period_forecasts_seed{s}.csv", index=False)
        report["seeds"][s] = {"patchtst_max_abs_diff_vs_saved": d_p, "C4a_max_abs_diff_vs_frozen": d_c, "rows": len(J)}
        if s == a.seeds[0]:
            ex = J[(J.store_id == a.store) & (J.category_id == a.category) & (J.origin == 144)].sort_values("h")
            say(f"\n  Example: 12-week C4a forecast for {a.store} x {a.category} from origin week 144 (units per week, UNSCORED):")
            say(ex[["h", "target_week", "target_week_start", "C4a_forecast"]].round(2).to_string(index=False))
            cat = J[J.origin == 144].groupby(["category_id", "h"]).C4a_forecast.sum().unstack().round(0)
            cat.to_csv(OUT / "C4a_category_totals_origin144_seed42.csv")
    ok = d_lgb < 1e-6 and all(v["patchtst_max_abs_diff_vs_saved"] < 1e-3 and v["C4a_max_abs_diff_vs_frozen"] < 1e-3 for v in report["seeds"].values())
    report["reproduced_saved_forecasts"] = ok
    report["note"] = "Forecasts for weeks 126-156 are UNSCORED: no actual sales of those weeks were read."
    json.dump(report, open(OUT / "forecast_run_report.json", "w"), indent=1, default=float)
    say(f"\nStep 5/5 {'OK - the saved models reproduce the saved forecasts.' if ok else 'WARNING - differences found, see forecast_run_report.json'}")
    say(f"Forecast files written to: {OUT}")
    (OUT / "forecast_run_log.txt").write_text("\n".join(LOG), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
