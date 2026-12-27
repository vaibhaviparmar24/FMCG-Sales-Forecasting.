"""Phase 22 Step 6 - aggregate-level side effects (validation), final parameter fit on folds 1-3, freeze, and UNSCORED
test-period forecasts for future untouched evaluation. Run: python -m src.p22.finalize"""
import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd

from src.models import common as cm
from src.p22.common import FC, P, SEEDS, attach, fold_frame, log, series_profile
from src.p22.model_experiments import SCALES, best_w, candidates, load, wape

O = P / "models"


def agg_wape(ev, yh):
    d = ev.assign(yhat=np.asarray(yh))
    out = {}
    for lab, keys in (("store_week", ["store_id"]), ("category_week", ["category_id"]), ("chain_week", [])):
        g = d.groupby(["origin", "h"] + keys)[["y", "yhat"]].sum()
        out[lab] = wape(g.yhat, g.y)
    return out


def main():
    rows = []
    for s in SEEDS:
        J = load(s)
        ev, res, _ = candidates(J, 3)
        for name in ("C0_ENS21_recipe_global_weight", "C4a_volume_group_scaling", "C4b_zero_share_group_scaling"):
            rows.append({"seed": s, "candidate": name, **agg_wape(ev, res[name])})
        f21 = attach(fold_frame(pd.read_parquet(FC / "P21_validation" / f"ENS21__seed{s}.parquet"), 3))
        rows.append({"seed": s, "candidate": "ENS21_frozen (in-sample)", **agg_wape(f21, f21.yhat)})
    A = pd.DataFrame(rows).groupby("candidate").mean(numeric_only=True).drop(columns="seed")
    A.reset_index().to_csv(O / "aggregate_side_effects_fold3.csv", index=False)
    S = pd.read_csv(O / "selection_rule_check.csv")
    chosen = S[S.selected]
    # final parameters on folds 1-3 (all validation folds; still no target > 125)
    J = load(42)
    wg = best_w(J)
    base = wg * J.m4 + (1 - wg) * J.lgb
    scales = {g: float(min(SCALES, key=lambda c: wape(c * base[d.index], d.y))) for g, d in J.groupby("volume_tercile")}
    wg_seed = {s: best_w(load(s)) for s in SEEDS}
    sel = {"frozen_at": dt.datetime.now().isoformat(timespec="seconds"), "final_test_weeks_read": False, "test_metrics_computed": False,
           "benchmark": "ENS21 (Phase 21)",
           "selected_candidate": chosen.candidate.tolist(),
           "decision": ("C4a_volume_group_scaling met all five D34 rules" if len(chosen) else "no candidate met the D34 rules; ENS21 retained"),
           "final_configuration": {"base": "w*PatchTST(E1) + (1-w)*LightGBM-median(P21)", "w_patchtst_by_seed_fitted_on_folds_1_3": wg_seed,
                                   "volume_tercile_scales_fitted_on_folds_1_3": scales,
                                   "volume_terciles_for_deployment": "series mean of observed weeks <= forecast origin's training end (125 for the test period)"},
           "known_trade_offs_validation_fold3": A.round(5).reset_index().to_dict("records"),
           "frozen_before_any_future_evaluation": True}
    json.dump(sel, open(P / "selection_p22.json", "w"), indent=1, default=float)
    h = hashlib.sha256(open(P / "selection_p22.json", "rb").read()).hexdigest()
    # unscored test-period forecasts (inputs <= origin; no actual after week 125 is read)
    terc = series_profile(125).set_index("sid").volume_tercile
    for s in SEEDS:
        m4 = pd.read_parquet(FC / "E1" / f"M4__seed{s}.parquet")[["sid", "origin", "h", "yhat"]].rename(columns={"yhat": "m4"})
        lg = pd.read_parquet(FC / "P21" / "M2_L1__seed42.parquet")[["sid", "origin", "h", "yhat"]].rename(columns={"yhat": "lgb"})
        K = m4.merge(lg, on=["sid", "origin", "h"])
        w = wg_seed[s]
        K["yhat"] = (w * K.m4 + (1 - w) * K.lgb) * K.sid.map(terc).map(scales).to_numpy()
        assert cm.check_complete(K, 1400)
        p = FC / "P22_frozen_unscored" / f"P22_C4a__seed{s}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        K[["sid", "origin", "h", "yhat"]].to_parquet(p, index=False)
    log("freeze", {"selection_sha256": h, **sel})
    print(A.round(5))


if __name__ == "__main__":
    print(cm.verify_approved()); main(); print(cm.verify_approved())
