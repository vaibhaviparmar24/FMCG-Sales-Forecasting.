"""Final integration (no new experiment, no tuning): assembles fold-3 VALIDATION forecasts for every genuinely evaluated
model from saved outputs (or by re-running frozen, deterministic code without saving into phase folders), computes the
standard metrics on one common set of scoring rows, and collects the PREVIOUSLY REUSED test-set-B metrics from the
existing result CSVs (no new test scoring). Run: python -m src.final.model_tables"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.models import common as cm

I = cm.ROOT / "integration_final"
T = I / "tables"
T.mkdir(parents=True, exist_ok=True)
FC = cm.ROOT / "outputs/forecasts/store_category"
SEEDS = cm.SEEDS
KEY = ["sid", "origin", "h"]

INVENTORY = [
    # id, name, family, phase, type, selected/rejected, reason
    ("M1", "Seasonal naive", "original", "E1 (Phases 9-15)", "Statistical baseline", "reference", "Baseline benchmark; not a candidate."),
    ("M2", "LightGBM (Tweedie)", "original", "E1", "Machine learning: gradient-boosted trees", "superseded", "Replaced by its median-loss version M2-L1 in Phase 21 (validation-supported)."),
    ("M3", "LSTM seq2seq", "original", "E1", "Deep learning: recurrent encoder-decoder", "not selected", "Weaker than M4 in E1; weight 0 in every later ensemble."),
    ("M4", "PatchTST", "original", "E1", "Deep learning: patch transformer", "benchmark", "Best original model in E1 (test set B); ensemble member in ENS19/ENS21."),
    ("M5", "STL-DCSInformer-ETS (base paper)", "original", "E1", "Hybrid: STL decomposition + Informer + ETS", "rejected", "Worse than the seasonal naive baseline on this weekly data."),
    ("M6", "MSTL-TFT-ETS (proposed; ran as TFT)", "original (proposed)", "E1", "Hybrid design; executed as Temporal Fusion Transformer (no eligible seasonal period)", "not selected", "Better than the base paper (Grade A) but behind M4/M3/M2; high seed variance."),
    ("M7", "M6 + LightGBM residual correction", "original (proposed)", "E1", "Hybrid + ML residual corrector", "not selected", "Retention failed for seed 42; effect changes sign across seeds."),
    ("M2-P19", "LightGBM Tweedie, tuned (lr 0.02, 31 leaves)", "tuned variant", "Phase 19", "ML", "not selected", "Negligible change vs M2 (test n.s.)."),
    ("M3-P19", "LSTM, learning rate 1e-4", "tuned variant", "Phase 19", "DL", "not selected", "Small gain vs M3; still behind M4."),
    ("ENS19", "Ensemble M4+M3+M2 (Phase 19 weights)", "ensemble", "Phase 19", "Weighted average", "not selected", "Equal to M4 on test B (Grade C)."),
    ("ENS19-EQ", "Equal-weight ensemble M4+M3+M2 (reference)", "ensemble (reference)", "Phase 19", "Average", "reference", "Reference only."),
    ("M2-L1", "LightGBM-median (L1 objective)", "tuned variant (loss)", "Phase 21", "ML", "component of C4a", "Validation and test-supported improvement over M2 (Grade A)."),
    ("ENS21", "Ensemble PatchTST + LightGBM-median (Phase 21 weights)", "ensemble", "Phase 21", "Weighted average", "general-purpose benchmark", "Best unscaled forecast; nearly unbiased; best at aggregated levels."),
    ("ENS21-REC", "ENS21 + WLS-variance reconciliation", "reconciliation variant", "Phase 21", "Hierarchical reconciliation", "rejected", "Worse on corrected validation and on test (Grade A against)."),
    ("M4-REC", "PatchTST + WLS-variance reconciliation", "reconciliation variant", "Phase 21", "Hierarchical reconciliation", "rejected", "Worse than M4 (Grade A against)."),
    ("C4a", "LightGBM-median (+PatchTST weight 0-0.10) x volume-tercile scaling", "calibration variant", "Phase 22", "Calibrated ensemble", "SELECTED (store x category weekly WAPE)", "Only candidate meeting all D34 rules; retained in Phase 23."),
    ("D3", "Volume-tercile PatchTST weights + tercile scaling", "calibration variant", "Phase 23", "Calibrated ensemble", "rejected", "Failed D35 rules (size, fold 2, CI, bias guard)."),
]
NAME = {r[0]: r[1] for r in INVENTORY}


def _silent_m1(origins):
    from src.models import m1_seasonal_naive as m1
    save, logr = cm.save_forecasts, cm.log_run
    cm.save_forecasts, cm.log_run = (lambda *a, **k: None), (lambda *a, **k: None)
    try:
        F, fb = m1.run(origins=list(origins))
    finally:
        cm.save_forecasts, cm.log_run = save, logr
    return F


def m7_fold3(seed):
    """Re-runs the frozen M7 retention step (m7_residual.py lines for the fold-3 evaluation) without saving anything."""
    import lightgbm as lgb
    from src.features.assemble import categorical_columns, feature_columns
    from src.models.m7_residual import PARAMS, ROUNDS, build
    X = _X.get("X")
    if X is None:
        X = _X["X"] = build("store_category", 1)
    cols = ["h" if c == "horizon" else c for c in feature_columns(X) if c != "sid"]
    cats = [c for c in categorical_columns(X) if c in cols]
    O = pd.read_parquet(FC / "oof" / f"M6_OOF__seed{seed}.parquet")
    A = O.merge(X.rename(columns={"horizon": "h"}), on=KEY, how="left")
    A = A[A.eval_mask].copy()
    A["m6"] = A.yhat
    A["e"] = A.y_target - A.m6
    feats = cols + ["m6"]
    tr = A[(A.fold < 3) & (A.target_week <= 113)]
    c1 = lgb.train(PARAMS, lgb.Dataset(tr[feats], tr.e, categorical_feature=cats), ROUNDS)
    ev = O[O.fold == 3][KEY + ["yhat"]].merge(X.rename(columns={"horizon": "h"}), on=KEY, how="left")
    ev["m6"] = ev.yhat
    ev["yhat"] = (ev.m6 + c1.predict(ev[feats])).clip(lower=0)
    chk = ev[ev.eval_mask]
    w7 = float((chk.y_target - chk.yhat).abs().sum() / chk.y_target.sum())
    return ev[KEY + ["yhat"]], w7


_X = {}


def validation_forecasts():
    """dict model_id -> {seed: DataFrame(sid, origin, h, yhat)} restricted to fold 3 (origins 113-124, targets <= 125)."""
    from src.p22 import common as c22
    from src.p23 import experiments as p23
    f3 = lambda d: c22.fold_frame(d, 3)[KEY + ["yhat"]]
    V = {}
    V["M1"] = {0: f3(_silent_m1(range(113, 125)))}
    V["M2"] = {42: f3(pd.read_parquet(FC / "P19_validation/M2_E1config__seed42.parquet"))}
    for m in ("M3", "M4", "M5", "M6"):
        V[m] = {s: f3(pd.read_parquet(FC / f"validation_fold3/{m}__seed{s}.parquet")) for s in SEEDS}
    m7, chk = {}, {}
    for s in SEEDS:
        d, w = m7_fold3(s)
        m7[s], chk[s] = f3(d), w
    V["M7"] = m7
    V["M2-P19"] = {42: f3(pd.read_parquet(FC / "P19_validation/M2__seed42.parquet"))}
    V["M3-P19"] = {s: f3(pd.read_parquet(FC / f"P19_validation/M3__seed{s}.parquet")) for s in SEEDS}
    W = pd.read_csv(cm.ROOT / "outputs/p19/ensemble_validation.csv")
    ens19, eq = {}, {}
    for r in W.itertuples():
        w = [float(x) for x in r.weights_M4_M3_M2.replace("np.float64(", "").replace(")", "").strip("()").split(",")]
        J = V["M4"][r.seed].merge(V["M3-P19"][r.seed], on=KEY, suffixes=("_4", "_3")).merge(V["M2-P19"][42], on=KEY)
        ens19[r.seed] = J[KEY].assign(yhat=(w[0] * J.yhat_4 + w[1] * J.yhat_3 + w[2] * J.yhat).clip(lower=0))
        eq[r.seed] = J[KEY].assign(yhat=((J.yhat_4 + J.yhat_3 + J.yhat) / 3).clip(lower=0))
    V["ENS19"], V["ENS19-EQ"] = ens19, eq
    V["M2-L1"] = {42: f3(pd.read_parquet(FC / "P21_validation/M2_L1__seed42.parquet"))}
    V["ENS21"] = {s: f3(pd.read_parquet(FC / f"P21_validation/ENS21__seed{s}.parquet")) for s in SEEDS}
    c4a, d3 = {}, {}
    for s in SEEDS:
        J = p23.load(s)
        ev, out, _ = p23.candidates(J, 3)
        c4a[s] = ev[KEY].assign(yhat=out["REF_C4a"])
        d3[s] = ev[KEY].assign(yhat=out["D3_tercile_weights_with_tercile_scaling"])
    V["C4a"], V["D3"] = c4a, d3
    return V, chk


def common_rows(V):
    from src.p22 import common as c22
    keys = None
    for m, d in V.items():
        for s, f in d.items():
            k = set(map(tuple, f[KEY].to_numpy()))
            keys = k if keys is None else keys & k
    K = pd.DataFrame(sorted(keys), columns=KEY)
    return c22.attach(K.assign(yhat=0.0)).drop(columns="yhat")


def main():
    from src.p22 import common as c22
    V, m7chk = validation_forecasts()
    R = common_rows(V)
    rows, hz, out_dir = [], [], I / "Individual_Model_Outputs" / "validation_forecasts_fold3"
    out_dir.mkdir(parents=True, exist_ok=True)
    for m, d in V.items():
        for s, f in d.items():
            E = R.merge(f, on=KEY, how="left")
            assert E.yhat.notna().all(), (m, s)
            rows.append({"model_id": m, "seed": s, **c22.metrics(E)})
            E["hgroup"] = pd.cut(E.h, [0, 4, 8, 12], labels=["h1-4", "h5-8", "h9-12"]).astype(str)
            for h, g in E.groupby("h"):
                hz.append({"model_id": m, "seed": s, "h": h, "WAPE": float((g.yhat - g.y).abs().sum() / g.y.sum()), "n": len(g)})
        s0 = 42 if 42 in d else list(d)[0]
        R.merge(d[s0], on=KEY)[["sid", "store_id", "category_id", "origin", "h", "target_week", "y", "yhat"]].rename(
            columns={"y": "actual", "yhat": "forecast"}).round(4).to_csv(out_dir / f"{m}_fold3_validation_seed{s0}.csv", index=False)
    A = pd.DataFrame(rows)
    A.to_csv(T / "validation_fold3_metrics_by_seed.csv", index=False)
    cols = ["WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "MAPE_zero_share_excluded", "Bias"]
    g = A.groupby("model_id")
    S = g[cols].mean().join(g.WAPE.std().rename("WAPE_sd")).join(g.seed.nunique().rename("n_seeds")).reset_index()
    S["n_rows"] = len(R)
    S["model"] = S.model_id.map(NAME)
    S.sort_values("WAPE").to_csv(T / "validation_fold3_metrics.csv", index=False)
    H = pd.DataFrame(hz).groupby(["model_id", "h"]).WAPE.mean().unstack()
    H.to_csv(T / "validation_fold3_wape_by_horizon.csv")
    # previously reused test set B metrics (read from existing result files; nothing re-scored)
    t21 = pd.read_csv(cm.ROOT / "outputs/p21/test_summary.csv")
    t19 = pd.read_csv(cm.ROOT / "outputs/p19/test_summary.csv")
    lab = {"M1 (E1)": "M1", "M2 (E1)": "M2", "M3 (E1)": "M3", "M4 (E1)": "M4", "M5 (E1)": "M5", "M6 (E1)": "M6", "M7 (E1)": "M7",
           "M2 (P19)": "M2-P19", "M3 (P19)": "M3-P19", "ENS_M4_M3_M2 (P19)": "ENS19", "M2_L1 (P21)": "M2-L1", "ENS21 (P21)": "ENS21",
           "ENS21_REC_WLS_var (P21)": "ENS21-REC", "M4_REC_WLS_var (P21)": "M4-REC"}
    TB = t21[t21.label.isin(lab)].assign(model_id=lambda d: d.label.map(lab))
    eq = t19[t19.label == "ENS_equal_reference (P19 tuned)"].assign(model_id="ENS19-EQ")
    TB = pd.concat([TB, eq], ignore_index=True)
    TB["model"] = TB.model_id.map(NAME)
    TB["status"] = "previously reused test set B (scored in Phases 15-21; not independent)"
    TB[["model_id", "model", "WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias", "WAPE_sd", "n_seeds", "status"]].sort_values("WAPE").to_csv(
        T / "test_setB_metrics_previously_reused.csv", index=False)
    th = pd.read_csv(cm.ROOT / "outputs/p21/test_wape_by_horizon.csv")
    th = th[th.label.isin(lab)].assign(model_id=lambda d: d.label.map(lab))
    th.to_csv(T / "test_setB_wape_by_horizon_previously_reused.csv", index=False)
    ml = pd.read_csv(cm.ROOT / "outputs/p21/test_multilevel_summary.csv")
    ml = ml[ml.label.isin(lab)].assign(model_id=lambda d: d.label.map(lab))
    ml.to_csv(T / "test_multilevel_previously_reused.csv", index=False)
    inv = pd.DataFrame(INVENTORY, columns=["model_id", "model", "family", "phase", "type", "final_status", "decision_reason"])
    inv["validation_fold3_available"] = inv.model_id.isin(V)
    inv["test_setB_available"] = inv.model_id.isin(TB.model_id)
    inv.to_csv(T / "model_inventory.csv", index=False)
    logm7 = {}
    for l in open(cm.ROOT / "outputs/logs/runs.jsonl"):
        r = json.loads(l)
        n = r.get("name") or r.get("run") or ""
        if n.startswith("M7/store_category/E1/seed"):
            logm7[int(n.split("seed")[1])] = r.get("info", r).get("retention_fold3_wape_M7")
    json.dump({"m7_fold3_recomputed": m7chk, "m7_fold3_logged_in_E1": logm7, "common_rows": len(R)},
              open(T / "reproduction_checks.json", "w"), indent=1, default=float)
    print(S.round(4).to_string()); print(m7chk, logm7, len(R))


if __name__ == "__main__":
    print(cm.verify_approved()); main(); print(cm.verify_approved())
