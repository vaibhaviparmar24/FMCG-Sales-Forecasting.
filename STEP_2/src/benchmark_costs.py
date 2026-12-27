"""Phase 9 step 1 - cost benchmark (frozen methodology 11.3; moved from Phase 4 to the start of Phase 9 by D12).

Measures on this machine (2 cores, torch threads 2) and applies the pre-registered rules:
  STL / MSTL fits per series-origin (50 series x 10 origins), ETS(A,A,M) and ETS(A,N,A) fits (50 x 3) and
  filtering (50 x 10), 2 training epochs of M3, M4, M5 and M6 on real sample tensors (sub-sample, projected to the
  full training set), one LightGBM fit, peak RAM.
Writes outputs/benchmark/costs.csv and outputs/benchmark/decisions.json. Run: python -m src.benchmark_costs
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
import psutil
import torch

from src.models import common as cm, deep, lssg, tasks

warnings.filterwarnings("ignore")
rng = np.random.default_rng(42)


def timed(f, *a):
    t = time.time(); r = f(*a); return r, time.time() - t


def main():
    print(cm.verify_approved())
    D = cm.load_level()
    rows = []
    sids = rng.choice(len(D["Y"]), 50, replace=False)
    origins = np.sort(rng.choice(np.arange(108, 156), 10, replace=False))
    for P in [(52,), (13,), (26,), (13, 26), (4, 13, 26), (4, 13, 26, 52)]:
        secs = []
        for i in sids:
            for t0 in origins:
                _, s = timed(lssg._decompose_one, (D["YF"][i], int(D["s"][i]), np.array([t0]), P, True))
                secs.append(s)
        rows.append({"unit": f"decomposition P={P}", "n": len(secs), "median_s": np.median(secs), "p90_s": np.quantile(secs, .9)})
        print(rows[-1])
    C = lssg.decompose(D, (52,), np.arange(104, 156), sids=sids[:20], save=False, procs=1)
    for kind, m in (("AAM", 52), ("ANA", 52), ("ANA", 13), ("ANA", 26)):
        fits, filt = [], []
        for a in range(20):
            for r in (110, 123, 136):
                j = r - 104
                z = C["S"][a, j, 0, :r]
                z = z[~np.isnan(z)].astype(float)
                if kind == "ANA" and m != 52:
                    z = z + 0.0
                c = 1 - z.min() if kind == "AAM" else 0.0
                (par, ok), s = timed(lssg._fit_ets, (z + c, m, kind))
                fits.append(s)
                if ok:
                    _, s2 = timed(lssg.ets_filter, z + c, par, m, kind)
                    filt.append(s2)
        rows.append({"unit": f"ETS({kind}) m={m} fit", "n": len(fits), "median_s": np.median(fits), "p90_s": np.quantile(fits, .9)})
        rows.append({"unit": f"ETS({kind}) m={m} filter", "n": len(filt), "median_s": np.median(filt), "p90_s": np.quantile(filt, .9)})
        print(rows[-2:])
    # deep models: 2 epochs on 3,000 real samples, projected per full training set (F = 125)
    Sfull = tasks.drop_unlabeled(tasks.plain_samples(D, 55, 124, 125))
    n_plain = len(Sfull)
    sub = tasks.subset(Sfull, rng.choice(n_plain, 3000, replace=False))
    tf_ = (D["woy"] / 52.0 - 0.5).astype(np.float32)
    nL, nF = len(D["lcols"]), len(sub.kidx) + 2
    makers = {
        "M3_LSTM": (lambda: deep.LSTMSeq2Seq(nL, nF, D["static_card"]), None, sub, n_plain),
        "M4_PatchTST": (lambda: deep.PatchTST(), None, sub, n_plain),
        "M6_TFT": (lambda: deep.TFT(2 + nL, nF, D["static_card"]), [0.1, 0.5, 0.9], sub, n_plain),
    }
    subm5 = tasks.subset(Sfull, rng.choice(n_plain, 3000, replace=False))
    subm5.time_feat = tf_
    n_m5 = int(np.sum([max(0, 124 - (104 + D["s"][i] - 1) + 1) for i in range(len(D["Y"]))]))
    makers["M5_DCSInformer(per component)"] = (lambda: deep.DCSInformer(nL), None, subm5, n_m5)
    for name, (mk, qs, S, n_full) in makers.items():
        torch.manual_seed(0)
        model = mk()
        opt = torch.optim.Adam(model.parameters(), 1e-3)
        ts = []
        for ep in range(2):
            t = time.time(); model.train()
            for i in range(0, len(S), 256):
                b = S.batch(np.arange(i, min(i + 256, len(S))))
                loss = deep.loss_fn(model, b, qs); opt.zero_grad(); loss.backward(); opt.step()
            ts.append(time.time() - t)
        per = np.mean(ts) / len(S)
        npar = sum(p.numel() for p in model.parameters())
        rows.append({"unit": f"{name} epoch", "n": len(S), "median_s": np.mean(ts), "p90_s": max(ts),
                     "params": npar, "full_train_samples": n_full, "projected_epoch_s": per * n_full,
                     "projected_50_epochs_h": per * n_full * 50 / 3600})
        print(rows[-1])
    # LightGBM
    import lightgbm as lgb
    from src.features.assemble import assemble_direct, feature_columns, load_features
    Fz = load_features()
    Dd, s_asm = timed(assemble_direct, Fz, range(13, 125), range(1, 13), 125)
    Dd = Dd[Dd.eval_mask]
    X, y = Dd[feature_columns(Dd)], Dd.y_target
    ds = lgb.Dataset(X, y, categorical_feature=["store_id", "category_id", "store_type", "store_state"], free_raw_data=False)
    _, s_fit = timed(lgb.train, {"objective": "tweedie", "learning_rate": 0.05, "num_leaves": 63, "verbose": -1,
                                 "num_threads": 2, "seed": 42}, ds, 200)
    rows.append({"unit": "LightGBM 200 rounds (direct table origins 13-124)", "n": len(X), "median_s": s_fit,
                 "p90_s": s_fit, "assemble_s": s_asm})
    rows.append({"unit": "peak RSS GB", "n": 1, "median_s": psutil.Process().memory_info().rss / 1e9, "p90_s": np.nan})
    print(rows[-2:])
    cost = pd.DataFrame(rows)
    cost.to_csv(cm.out("benchmark", "costs.csv"), index=False)

    # ---------------- pre-registered decision rules (11.3)
    get = lambda u: float(cost.loc[cost.unit == u, "median_s"].iloc[0])
    dec = {}
    n_m5_orig = n_m5
    dec["M5_decomposition_cpu_h"] = get("decomposition P=(52,)") * 1400 * 52 / 3600
    dec["M5_decomposition_stride"] = 1 if dec["M5_decomposition_cpu_h"] <= 4 else 2
    dec["M6_decomposition_cpu_h_worst(P=4,13,26,52; origins 104-155)"] = get("decomposition P=(4, 13, 26, 52)") * 1400 * 52 / 3600
    dec["M6_decomposition_cpu_h_P=13,26 origins 52-155"] = get("decomposition P=(13, 26)") * 1400 * 104 / 3600
    dec["ETS_AAM_refit_cpu_h"] = get("ETS(AAM) m=52 fit") * 1400 * 4 / 3600
    dec["ETS_refit_b_E"] = 13 if dec["ETS_AAM_refit_cpu_h"] <= 2 else 26
    for k in ("M3_LSTM", "M4_PatchTST", "M6_TFT", "M5_DCSInformer(per component)"):
        hrs = float(cost.loc[cost.unit == f"{k} epoch", "projected_50_epochs_h"].iloc[0])
        dec[f"{k}_projected_50_epochs_h"] = hrs
        dec[f"{k}_rule3_action"] = "none" if hrs <= 2 else "training-origin stride 2 (then half hidden, then 50% windows)"
    ep = {k: float(cost.loc[cost.unit == f"{k} epoch", "projected_epoch_s"].iloc[0]) for k in
          ("M3_LSTM", "M4_PatchTST", "M6_TFT", "M5_DCSInformer(per component)")}
    # E1 worst case: per seed, fold-3 run (<= 50 epochs, ~80% of the samples) + final run (<= 50 epochs);
    # M5 = 2 component networks; M6 also folds 1-2 (for M7, ~60% / 70% of the samples).
    e1 = 3 * 50 * (1.8 * ep["M3_LSTM"] + 1.8 * ep["M4_PatchTST"] + 2 * 1.5 * ep["M5_DCSInformer(per component)"]
                   + (1.8 + 0.6 + 0.7) * ep["M6_TFT"]) / 3600
    dec["E1_worst_case_cpu_h(50 epochs everywhere)"] = e1
    dec["E1_rule4"] = "proceed with 3 seeds" if e1 <= 24 else "report to user and wait (rule 11.3.4)"
    json.dump(dec, open(cm.out("benchmark", "decisions.json"), "w"), indent=1, default=float)
    print(json.dumps(dec, indent=1, default=float))
    print(cm.verify_approved())


if __name__ == "__main__":
    main()
