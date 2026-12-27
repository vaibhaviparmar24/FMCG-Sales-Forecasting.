"""Phase 21 (deviation D33): median-loss LightGBM, rebuilt ensemble and hierarchical reconciliation (MinT).

Plan and frozen decision rules: reports/12_Phase21_D33_Plan.md. Nothing from Phases 1-20 is overwritten: outputs go to
outputs/p21/, outputs/forecasts/store_category/P21*, models/M2_store_category_P21_L1/. Run logs go to outputs/p21/runs_p21.jsonl
(the shared outputs/logs/runs.jsonl is left untouched).

Steps (python -m src.models.p21_experiment <step>):
  check-loss    verify numerically that M3/M4 (deep.loss_fn, qs=None) already use the L1 = median loss
  tune-m2       M2 with objective l1 on the D31 grid, early stopping on fold 3; final refit (labels <= 125)
  ensemble      ENS21 = w4*M4 + w3*M3(P19) + w2*M2*, weights per seed on fold-3 validation, split-half check
  upper-ets     upper-level (chain, category, store) damped-trend ETS base forecasts for validation origins 113-124
  recon-select  hierarchy diagnostics + reconciliation methods compared on origins 119-124 (W from 113-118)
  freeze        outputs/p21/selection_p21.json (no target after week 125 has been read)
  recon-apply   upper ETS for test origins 125-155, W from all fold-3 residuals, reconciled test forecasts
  evaluate      scores the test set ONCE (lock file), inference and multi-level table
  repro         reproducibility checks (M2 refit, ETS, reconciliation recomputed -> identical)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.models import common as cm

P = cm.ROOT / "outputs" / "p21"
P.mkdir(parents=True, exist_ok=True)
FC = cm.ROOT / "outputs" / "forecasts" / "store_category"
SEL = P / "selection_p21.json"
LOCK = P / "TEST_SCORED.lock"
VAL_LAST_TARGET = 125


def _log_run(name, info):                                   # P21 runs log (keeps outputs/logs/runs.jsonl unchanged)
    with open(P / "runs_p21.jsonl", "a") as f:
        f.write(json.dumps({"run": name, "time": dt.datetime.now().isoformat(timespec="seconds"), **info}, default=float) + "\n")


cm.log_run = _log_run


def log(step, info):
    with open(P / "experiment_log.jsonl", "a") as f:
        f.write(json.dumps({"step": step, "time": dt.datetime.now().isoformat(timespec="seconds"), **info}, default=float) + "\n")
    print(step, json.dumps(info, default=float)[:1500])


def save(df, model, seed, variant):
    p = FC / variant / f"{model}__seed{seed}.parquet"
    assert not p.exists() or variant.startswith("P21"), p                # never write outside P21 folders
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    return p


def val_truth(D, sid, week):
    """Guarded access to actuals during selection: targets must be <= week 125 (validation)."""
    week = np.asarray(week)
    assert week.max() <= VAL_LAST_TARGET, f"leakage guard: target week {week.max()} > {VAL_LAST_TARGET}"
    return D["Y"][np.asarray(sid), week - 1]


def val_frame(V, lo=113, hi=124):
    return V[V.origin.between(lo, hi) & (V.origin + V.h <= VAL_LAST_TARGET)]


def wape_val(V, D, lo=113, hi=124):
    V = val_frame(V, lo, hi)
    y = val_truth(D, V.sid.to_numpy(), (V.origin + V.h).to_numpy())
    ok = ~np.isnan(y)
    return float(np.abs(V.yhat.to_numpy()[ok] - y[ok]).sum() / y[ok].sum())


# ------------------------------------------------------------------------------------------------ 1 loss check
def check_loss():
    import torch
    from src.models import deep
    rng = np.random.default_rng(0)
    y = torch.tensor(rng.poisson(6.8, (64, 12)).astype(np.float32))
    pred = torch.tensor(rng.normal(6.8, 2, (64, 12)).astype(np.float32))

    class Dummy(torch.nn.Module):
        def forward(self, b):
            return pred
    b = {"base": torch.zeros(64, 12), "sd": torch.ones(64, 12), "mu": torch.zeros(64, 12), "label": y}
    l_code = float(deep.loss_fn(Dummy(), b, None))
    l_mae = float((pred - y).abs().mean())
    l_pin = float(deep.quantile_loss(pred[..., None], y, torch.ones_like(y), [0.5]))
    info = {"deep_loss_fn_qs_None": l_code, "mean_absolute_error": l_mae, "pinball_q0.5": l_pin,
            "is_L1": abs(l_code - l_mae) < 1e-5, "L1_equals_2x_pinball_0.5": abs(l_mae - 2 * l_pin) < 1e-5,
            "conclusion": "M3 and M4 (qs=None) are trained with the L1 loss, whose minimiser is the conditional median; "
                          "their E1/P19 versions are already median-loss models. M6 uses pinball with P50. Only M2 (Tweedie) "
                          "targets the mean."}
    assert info["is_L1"] and info["L1_equals_2x_pinball_0.5"]
    log("check_loss", info)


# ------------------------------------------------------------------------------------------------ 2 M2 L1
def tune_m2():
    import lightgbm as lgb
    from src.features.assemble import categorical_columns, feature_columns
    from src.models.m2_lightgbm import PARAMS, build as m2build
    D = cm.load_level()
    X = m2build()
    cols = [c for c in feature_columns(X) if c != "sid"]
    cats = [c for c in categorical_columns(X) if c in cols]
    tr = X.eval_mask & (X.origin <= 124)
    f3_tr = tr & (X.target_week <= 113)
    f3_va = X.eval_mask & X.origin.between(113, 124) & (X.target_week <= 125)
    assert X.loc[f3_tr, "target_week"].max() <= 113 and X.loc[f3_va, "target_week"].max() <= 125      # leakage check
    va_all = X[X.origin.between(113, 124) & (X.target_week <= 125)]
    d_tr = lgb.Dataset(X.loc[f3_tr, cols], X.loc[f3_tr, "y_target"], categorical_feature=cats, free_raw_data=False)
    d_va = lgb.Dataset(X.loc[f3_va, cols], X.loc[f3_va, "y_target"], categorical_feature=cats, reference=d_tr)
    base = {k: v for k, v in PARAMS.items() if k != "tweedie_variance_power"}
    rows, preds = [], {}
    for lr, nl, md in itertools.product([0.05, 0.02], [31, 63, 127], [100, 300]):
        p = {**base, "objective": "l1", "learning_rate": lr, "num_leaves": nl, "min_data_in_leaf": md}
        m = lgb.train(p, d_tr, 5000, valid_sets=[d_va], callbacks=[lgb.early_stopping(100, verbose=False)])
        V = va_all[["sid", "origin"]].assign(h=va_all.horizon.to_numpy(), yhat=m.predict(va_all[cols], num_iteration=m.best_iteration).clip(0))
        key = f"l1_lr{lr}_leaves{nl}_min{md}"
        rows.append({"config": key, "objective": "l1", "learning_rate": lr, "num_leaves": nl, "min_data_in_leaf": md,
                     "best_rounds": int(m.best_iteration), "val_wape": wape_val(V, D)})
        preds[key] = V
        print(rows[-1], flush=True)
    G = pd.DataFrame(rows).sort_values("val_wape")
    ref = {"M2 E1 (Tweedie)": wape_val(pd.read_parquet(FC / "P19_validation/M2_E1config__seed42.parquet"), D),
           "M2 P19 (Tweedie, tuned)": wape_val(pd.read_parquet(FC / "P19_validation/M2__seed42.parquet"), D)}
    G.to_csv(P / "m2_l1_grid_validation.csv", index=False)
    best = G.iloc[0]
    save(preds[best.config], "M2_L1", 42, "P21_validation")
    p = {**base, "objective": "l1", "learning_rate": best.learning_rate, "num_leaves": int(best.num_leaves),
         "min_data_in_leaf": int(best.min_data_in_leaf)}
    final_tr = tr & (X.target_week <= 125)
    assert X.loc[final_tr, "target_week"].max() <= 125
    model = lgb.train(p, lgb.Dataset(X.loc[final_tr, cols], X.loc[final_tr, "y_target"], categorical_feature=cats), int(best.best_rounds))
    te = X[X.origin.between(125, 155)].copy()
    te["yhat_raw"] = model.predict(te[cols]); te["yhat"] = te.yhat_raw.clip(lower=0)
    F = te.rename(columns={"horizon": "h"})[["sid", "origin", "h", "yhat", "yhat_raw"]]
    assert cm.check_complete(F, 1400)
    save(F, "M2_L1", 42, "P21")
    mp = cm.ROOT / "models" / "M2_store_category_P21_L1"
    mp.mkdir(parents=True, exist_ok=True)
    model.save_model(str(mp / "model.txt"))
    json.dump(p | {"num_boost_round": int(best.best_rounds)}, open(mp / "params.json", "w"), indent=1)
    best_ref = min(ref.values())
    info = {"selected_l1_config": best.config, "params": p, "rounds": int(best.best_rounds),
            "val_wape_M2_L1": best.val_wape, "val_wape_references": ref,
            "H1_M2_L1_beats_best_existing_on_validation": bool(best.val_wape < best_ref),
            "test_forecast_sha256": hashlib.sha256(F.yhat.to_numpy().tobytes()).hexdigest()}
    log("tune_m2", info)


# ------------------------------------------------------------------------------------------------ 3 ensemble
def _simplex(step=0.05):
    g = np.round(np.arange(0, 1 + 1e-9, step), 2)
    return [(a, b, round(1 - a - b, 2)) for a in g for b in g if a + b <= 1 + 1e-9]


def _w(yh, y):
    return float(np.abs(yh - y).sum() / y.sum())


def ensemble():
    D = cm.load_level()
    t = {r["step"]: r for r in map(json.loads, open(P / "experiment_log.jsonl"))}["tune_m2"]
    use_l1 = t["H1_M2_L1_beats_best_existing_on_validation"]
    m2_name = ("P21", "M2_L1") if use_l1 else ("P19", "M2")
    m2v = pd.read_parquet(FC / f"{m2_name[0]}_validation" / f"{m2_name[1]}__seed42.parquet")
    m2t = pd.read_parquet(FC / m2_name[0] / f"{m2_name[1]}__seed42.parquet")
    key, rows, grid = ["sid", "origin", "h"], [], _simplex()
    for s in cm.SEEDS:
        V = {"M4": pd.read_parquet(FC / "validation_fold3" / f"M4__seed{s}.parquet"),
             "M3": pd.read_parquet(FC / "P19_validation" / f"M3__seed{s}.parquet"), "M2": m2v}
        J = None
        for m, v in V.items():
            v = val_frame(v)[key + ["yhat"]].rename(columns={"yhat": m})
            J = v if J is None else J.merge(v, on=key)
        J["y"] = val_truth(D, J.sid.to_numpy(), (J.origin + J.h).to_numpy())
        J = J[J.y.notna()]

        def best(df):
            return min((_w(w[0] * df.M4 + w[1] * df.M3 + w[2] * df.M2, df.y), w) for w in grid)
        wv, w = best(J)
        a, b = J[J.origin <= 118], J[J.origin >= 119]
        _, wa = best(a)
        sh = {"ens_fit_113_118_scored_119_124": _w(wa[0] * b.M4 + wa[1] * b.M3 + wa[2] * b.M2, b.y),
              **{f"{m}_119_124": _w(b[m], b.y) for m in ("M4", "M3", "M2")}}
        best_single = min(sh[f"{m}_119_124"] for m in ("M4", "M3", "M2"))
        info = {"seed": s, "M2_member": "/".join(m2_name), "weights_M4_M3_M2": list(w), "val_wape_ens_in_sample": wv,
                **{f"val_wape_{m}": _w(J[m], J.y) for m in ("M4", "M3", "M2")},
                "val_wape_equal": _w((J.M4 + J.M3 + J.M2) / 3, J.y), **sh,
                "H2_split_half_beats_best_single": bool(sh["ens_fit_113_118_scored_119_124"] < best_single)}
        rows.append(info)
        Vm = {m: v[key + ["yhat"]].rename(columns={"yhat": m}) for m, v in V.items()}
        EV = Vm["M4"].merge(Vm["M3"], on=key).merge(Vm["M2"], on=key)
        save(EV[key].assign(yhat=(w[0] * EV.M4 + w[1] * EV.M3 + w[2] * EV.M2).clip(lower=0)), "ENS21", s, "P21_validation")
        T = {"M4": pd.read_parquet(FC / "E1" / f"M4__seed{s}.parquet"), "M3": pd.read_parquet(FC / "P19" / f"M3__seed{s}.parquet"),
             "M2": m2t}
        K = None
        for m, tt in T.items():
            tt = tt[key + ["yhat"]].rename(columns={"yhat": m})
            K = tt if K is None else K.merge(tt, on=key)
        E = K[key].assign(yhat=(w[0] * K.M4 + w[1] * K.M3 + w[2] * K.M2).clip(lower=0))
        assert cm.check_complete(E, 1400)
        save(E, "ENS21", s, "P21")
        log(f"ensemble/seed{s}", info)
    pd.DataFrame(rows).to_csv(P / "ensemble21_validation.csv", index=False)


# ------------------------------------------------------------------------------------------------ 4 hierarchy
def hierarchy(D):
    k = D["keys"].sort_values("sid").reset_index(drop=True)
    assert (k.sid.to_numpy() == np.arange(len(k))).all()
    cats, stores = sorted(k.category_id.astype(str).unique()), sorted(k.store_id.astype(str).unique())
    n = len(k)
    rows = [np.ones(n)]
    rows += [(k.category_id.astype(str) == c).to_numpy(float) for c in cats]
    rows += [(k.store_id.astype(str) == s).to_numpy(float) for s in stores]
    S = np.vstack(rows + [np.eye(n)])
    names = ["chain"] + [f"cat:{c}" for c in cats] + [f"store:{s}" for s in stores] + [f"sid:{i}" for i in range(n)]
    return S, names


def _ets_one(args):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y, = args
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            f = ExponentialSmoothing(y, trend="add", damped_trend=True, initialization_method="estimated").fit()
            out, ok = np.asarray(f.forecast(cm.H)), True
        except Exception:
            out, ok = np.repeat(y[-4:].mean(), cm.H), False
    return np.maximum(out, 0), ok


def ets_upper(D, origins):
    S, names = hierarchy(D)
    U = S[:151] @ D["YF"]                                    # input-filled upper histories (frozen input rule 3.6)
    jobs, idx = [], []
    for o in origins:
        hist = U[:, o - 52:o]                                # weeks o-51 .. o (only data up to the origin)
        assert hist.shape[1] == 52 and not np.isnan(hist).any()
        for j in range(151):
            jobs.append((hist[j],)); idx.append((j, o))
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(_ets_one, jobs, chunksize=64))
    rows = []
    for (j, o), (f, ok) in zip(idx, res):
        for h in range(1, cm.H + 1):
            if o + h <= cm.N_WEEKS:
                rows.append((j, names[j], o, h, f[h - 1], ok))
    return pd.DataFrame(rows, columns=["node", "name", "origin", "h", "yhat", "fit_ok"])


def upper_ets():
    D = cm.load_level()
    U = ets_upper(D, range(113, 125))
    U.to_parquet(P / "upper_ets_validation.parquet", index=False)
    log("upper_ets_validation", {"rows": len(U), "fit_failures": int((~U.fit_ok).sum() / cm.H)})


def _matrix(B, U, origins, last_target=None):
    """Stack base forecasts into 1551 x n_obs (columns = (origin, h))."""
    cols = sorted({(o, h) for o, h in zip(B.origin, B.h) if o in origins and (last_target is None or o + h <= last_target)})
    ci = {c: i for i, c in enumerate(cols)}
    M = np.full((1551, len(cols)), np.nan)
    b = B[[(o, h) in ci for o, h in zip(B.origin, B.h)]]
    M[151 + b.sid.to_numpy(), [ci[(o, h)] for o, h in zip(b.origin, b.h)]] = b.yhat.to_numpy()
    u = U[[(o, h) in ci for o, h in zip(U.origin, U.h)]]
    M[u.node.to_numpy(), [ci[(o, h)] for o, h in zip(u.origin, u.h)]] = u.yhat.to_numpy()
    keep = ~np.isnan(M).any(0)       # validation only: (origin 124, h 1) lacks 13 bottom forecasts (samples without labels)
    assert last_target is not None or keep.all(), "incomplete test base forecasts"
    if not keep.all():
        _matrix.dropped = [cols[i] for i in np.where(~keep)[0]]
    return M[:, keep], [c for c, k in zip(cols, keep) if k]


def shrink_cov(E):
    """Schafer-Strimmer shrinkage towards the diagonal (as in MinT-shrink, Wickramasuriya et al. 2019). E: n x m residuals."""
    n = E.shape[0]
    cov = E.T @ E / n
    sd = np.sqrt(np.diag(cov))
    xs = E / sd
    corm = cov / np.outer(sd, sd)
    v = (1 / (n * (n - 1))) * ((xs ** 2).T @ (xs ** 2) - (1 / n) * (xs.T @ xs) ** 2)
    np.fill_diagonal(v, 0)
    d = corm ** 2
    np.fill_diagonal(d, 0)
    lam = float(np.clip(v.sum() / d.sum(), 0, 1))
    W = lam * np.diag(np.diag(cov)) + (1 - lam) * cov
    return W, lam


def G_matrix(S, W):
    if W.ndim == 1:
        Wi = np.diag(1 / W)
    else:
        Wi = np.linalg.inv(W)
    A = S.T @ Wi
    return np.linalg.solve(A @ S, A)


def residual_W(D, S, B, U, origins, last_target=VAL_LAST_TARGET):
    M, cols = _matrix(B, U, origins, last_target)
    weeks = np.array([o + h for o, h in cols])
    assert weeks.max() <= last_target <= VAL_LAST_TARGET
    Y = S @ D["YF"][:, weeks - 1]                             # input-filled actuals (covariance estimation only)
    E = (M - Y).T
    W_var = (E ** 2).mean(0) + 1e-9
    Wsh, lam = shrink_cov(E)
    return {"OLS": np.ones(1551), "WLS_struct": S.sum(1), "WLS_var": W_var, "MinT_shrink": Wsh}, lam, E.shape[0]


def reconcile(S, G, M):
    bt = np.clip(G @ M, 0, None)                              # reconciled bottom, clipped; upper = S @ bt (coherent)
    return bt


def to_frame(bt, cols):
    df = pd.DataFrame({"sid": np.tile(np.arange(1400), len(cols)), "origin": np.repeat([c[0] for c in cols], 1400),
                       "h": np.repeat([c[1] for c in cols], 1400), "yhat": bt.T.ravel()})
    return df


def recon_select():
    D = cm.load_level()
    S, names = hierarchy(D)
    U = pd.read_parquet(P / "upper_ets_validation.parquet")
    # ---- diagnostics
    Yv = D["Y"][:, 113:125]
    ok_cols = ~np.isnan(Yv).any(0)
    up_from_bottom = S[:151] @ np.nan_to_num(Yv)
    diag = {"S_shape": list(S.shape), "rank_S": int(np.linalg.matrix_rank(S)),
            "chain_row_sum": float(S[0].sum()), "category_row_sums": sorted(set(S[1:11].sum(1).astype(int).tolist())),
            "store_row_sums": sorted(set(S[11:151].sum(1).astype(int).tolist())),
            "each_bottom_in_one_category_and_one_store": bool((S[1:11].sum(0) == 1).all() and (S[11:151].sum(0) == 1).all()),
            "aggregation_consistency_max_abs_diff": float(np.abs(up_from_bottom[0] - up_from_bottom[1:11].sum(0)).max()
                                                         + np.abs(up_from_bottom[0] - up_from_bottom[11:151].sum(0)).max()),
            "validation_weeks_with_complete_bottom_actuals": int(ok_cols.sum())}
    rows, per = [], {}
    bases = [(f"ENS21_seed{s}", pd.read_parquet(FC / "P21_validation" / f"ENS21__seed{s}.parquet")) for s in cm.SEEDS] + \
            [(f"M4_seed{s}", pd.read_parquet(FC / "validation_fold3" / f"M4__seed{s}.parquet")) for s in cm.SEEDS]
    for label, B in bases:
        Ws, lam, n_obs = residual_W(D, S, B, U, range(113, 119), last_target=119)   # D33-A1: targets <= 119 only
        M2_, cols = _matrix(B, U, range(119, 125), VAL_LAST_TARGET)
        weeks = np.array([o + h for o, h in cols])
        Yb = val_truth(D, np.repeat(np.arange(1400)[:, None], len(cols), 1).ravel(),
                       np.tile(weeks, 1400)).reshape(1400, len(cols))
        okb = ~np.isnan(Yb)
        res = {"unreconciled": _w(M2_[151:][okb], Yb[okb])}
        ev = np.linalg.eigvalsh(Ws["MinT_shrink"])
        for mth, W in Ws.items():
            G = G_matrix(S, W)
            assert np.allclose(G @ S, np.eye(1400), atol=1e-6)            # unbiasedness: coherent forecasts unchanged
            bt = reconcile(S, G, M2_)
            res[mth] = _w(bt[okb], Yb[okb])
        # upper-level comparison (ETS base vs aggregated bottom base), common mask
        upYF = S[:151] @ D["YF"][:, weeks - 1]               # input-filled upper actuals (diagnostic only)
        res_up = {"upper_ETS_wape_cat": _w(M2_[1:11], upYF[1:11]), "upper_bottomup_wape_cat": _w(S[1:11] @ M2_[151:], upYF[1:11]),
                  "upper_ETS_wape_store": _w(M2_[11:151], upYF[11:151]),
                  "upper_bottomup_wape_store": _w(S[11:151] @ M2_[151:], upYF[11:151]),
                  "upper_ETS_wape_chain": _w(M2_[0], upYF[0]), "upper_bottomup_wape_chain": _w(S[0] @ M2_[151:], upYF[0])}
        rows.append({"base": label, "residual_obs_113_118_targets_le_119": n_obs, "shrinkage_lambda": lam, "W_min_eigenvalue": float(ev.min()),
                     **{f"bottom_wape_119_124_{k}": v for k, v in res.items()}, **res_up})
        print(rows[-1], flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(P / "reconciliation_validation.csv", index=False)
    methods = ["OLS", "WLS_struct", "WLS_var", "MinT_shrink"]
    ens = R[R.base.str.startswith("ENS21")]
    mean = {m: float(ens[f"bottom_wape_119_124_{m}"].mean()) for m in methods + ["unreconciled"]}
    best = min(methods, key=mean.get)
    info = {"diagnostics": diag, "mean_bottom_wape_119_124_ENS21": mean, "best_method": best,
            "H3_reconciliation_beats_unreconciled": bool(mean[best] < mean["unreconciled"]),
            "all_seeds_improve": bool((ens[f"bottom_wape_119_124_{best}"] < ens.bottom_wape_119_124_unreconciled).all())}
    log("recon_select", info)


# ------------------------------------------------------------------------------------------------ 5 freeze
def freeze():
    L = {}
    for r in map(json.loads, open(P / "experiment_log.jsonl")):
        L[r["step"]] = r
    t, rc = L["tune_m2"], L["recon_select"]
    E = pd.read_csv(P / "ensemble21_validation.csv")
    apply_rec = rc["H3_reconciliation_beats_unreconciled"] and rc["all_seeds_improve"]
    sel = {
        "frozen_at": dt.datetime.now().isoformat(timespec="seconds"),
        "no_target_after_week_125_read_before_freeze": True,
        "M3_M4": "unchanged: already trained with the L1 (median) loss (check_loss)",
        "M2": {"L1_selected_config": t["selected_l1_config"], "val_wape_L1": t["val_wape_M2_L1"],
               "val_wape_existing": t["val_wape_references"],
               "decision": "use M2_L1 in the ensemble" if t["H1_M2_L1_beats_best_existing_on_validation"] else
               "keep existing M2 (P19 Tweedie); M2_L1 scored for transparency"},
        "ensemble": {"members": "M4 (E1) + M3 (P19) + " + E.M2_member.iloc[0], "weights_by_seed": dict(zip(E.seed.astype(str), E.weights_M4_M3_M2)),
                     "split_half_beats_best_single_all_seeds": bool(E.H2_split_half_beats_best_single.all()),
                     "recommend_over_M4": bool(E.H2_split_half_beats_best_single.all())},
        "reconciliation": {"method": rc["best_method"], "apply": bool(apply_rec),
                           "validation_mean_bottom_wape_119_124": rc["mean_bottom_wape_119_124_ENS21"],
                           "W_for_test": "re-estimated on all fold-3 residuals (origins 113-124, targets <= 125)",
                           "upper_base": "damped-trend ETS on last 52 input-filled weeks"},
        "test_models_to_score": ["M2_L1 (P21, seed 42)", "ENS21 (P21, 3 seeds)", f"ENS21_REC_{rc['best_method']} (P21, 3 seeds)",
                                 f"M4_REC_{rc['best_method']} (P21, 3 seeds)"],
        "references": ["M4 (E1)", "M3 (E1)", "M3 (P19)", "M2 (E1)", "M2 (P19)", "ENS_M4_M3_M2 (P19)", "M6 (E1)", "M7 (E1)",
                       "M5 (E1)", "M1 (E1)"],
        "frozen_before_test_scoring": True}
    assert not LOCK.exists()
    json.dump(sel, open(SEL, "w"), indent=1, default=float)
    sel_hash = hashlib.sha256(open(SEL, "rb").read()).hexdigest()
    log("freeze", {"selection_sha256": sel_hash, **sel})


# ------------------------------------------------------------------------------------------------ 6 apply to test
def recon_apply():
    sel = json.load(open(SEL))
    assert sel["frozen_before_test_scoring"]
    D = cm.load_level()
    S, _ = hierarchy(D)
    Uv = pd.read_parquet(P / "upper_ets_validation.parquet")
    Ut = ets_upper(D, range(125, 156))
    Ut.to_parquet(P / "upper_ets_test.parquet", index=False)
    mth = sel["reconciliation"]["method"]
    out = {}
    for name, vdir, tdir in (("ENS21", ("P21_validation", "ENS21"), ("P21", "ENS21")),
                             ("M4", ("validation_fold3", "M4"), ("E1", "M4"))):
        for s in cm.SEEDS:
            Bv = pd.read_parquet(FC / vdir[0] / f"{vdir[1]}__seed{s}.parquet")
            Ws, lam, n = residual_W(D, S, Bv, Uv, range(113, 125))
            G = G_matrix(S, Ws[mth])
            Bt = pd.read_parquet(FC / tdir[0] / f"{tdir[1]}__seed{s}.parquet")
            M, cols = _matrix(Bt, Ut, range(125, 156))
            bt = reconcile(S, G, M)
            F = to_frame(bt, cols)
            assert cm.check_complete(F, 1400)
            save(F, f"{name}_REC_{mth}", s, "P21")
            coh = float(np.abs(S[:151] @ bt - (S @ bt)[:151]).max())
            out[f"{name}_seed{s}"] = {"lambda": lam, "residual_obs": n, "coherence_max_abs": coh,
                                      "clipped_share": float((G @ M < 0).mean()),
                                      "mean_abs_adjustment": float(np.abs(bt - M[151:]).mean())}
    log("recon_apply", {"method": mth, "ets_fit_failures_test": int((~Ut.fit_ok).sum() / cm.H), **out})


# ------------------------------------------------------------------------------------------------ 7 single test scoring
def evaluate():
    from src.evaluation import inference as inf, metrics as ev
    from src.evaluation.multilevel import level_metrics
    sel = json.load(open(SEL))
    assert sel["frozen_before_test_scoring"]
    assert not LOCK.exists(), "test set already scored once for Phase 21"
    LOCK.write_text(json.dumps({"scored_at": dt.datetime.now().isoformat(timespec="seconds"),
                                "selection_sha256": hashlib.sha256(open(SEL, "rb").read()).hexdigest()}))
    mth = sel["reconciliation"]["method"]
    new = [("M2_L1", "P21", [42]), ("ENS21", "P21", cm.SEEDS), (f"ENS21_REC_{mth}", "P21", cm.SEEDS), (f"M4_REC_{mth}", "P21", cm.SEEDS)]
    ref = [("M4", "E1", cm.SEEDS), ("M3", "E1", cm.SEEDS), ("M3", "P19", cm.SEEDS), ("M2", "E1", [42]), ("M2", "P19", [42]),
           ("ENS_M4_M3_M2", "P19", cm.SEEDS), ("M6", "E1", cm.SEEDS), ("M7", "E1", cm.SEEDS), ("M5", "E1", cm.SEEDS), ("M1", "E1", [0])]
    rows, ml = [], []
    for m, var, seeds in new + ref:
        for s in seeds:
            t = ev.all_metrics(m, s, var)
            t["label"] = f"{m} ({var})"
            t["phase21_new"] = var == "P21"
            rows.append(t)
            for r in level_metrics(ev.scored(m, s, var)):
                ml.append({"label": f"{m} ({var})", "seed": s, **r})
    T = pd.concat(rows, ignore_index=True)
    T.to_csv(P / "test_metrics_all.csv", index=False)
    cols = ["WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "MAPE_excluded_zero_share", "Bias"]
    g = T[T.view == "B"].groupby("label")
    Sm = g[cols].mean().join(g.WAPE.std().rename("WAPE_sd")).join(g.seed.nunique().rename("n_seeds")).sort_values("WAPE")
    Sm["descriptive_score_100_minus_WAPE"] = 100 * (1 - Sm.WAPE)
    Sm.reset_index().to_csv(P / "test_summary.csv", index=False)
    H = T[T.view.isin(["B_h1-4", "B_h5-8", "B_h9-12"])].groupby(["label", "view"]).WAPE.mean().unstack()
    H.reset_index().to_csv(P / "test_wape_by_horizon.csv", index=False)
    ML = pd.DataFrame(ml)
    MLs = ML.groupby(["level", "label"])[["WAPE", "MAE", "RMSE", "Bias"]].mean().reset_index()
    MLs.to_csv(P / "test_multilevel_summary.csv", index=False)
    pairs = [("M2_L1", "P21", "M2", "E1", "M2 L1 vs M2 E1"), ("M2_L1", "P21", "M2", "P19", "M2 L1 vs M2 P19"),
             ("ENS21", "P21", "M4", "E1", "ENS21 vs M4"), ("ENS21", "P21", "ENS_M4_M3_M2", "P19", "ENS21 vs ENS P19"),
             (f"ENS21_REC_{mth}", "P21", "ENS21", "P21", "ENS21 reconciled vs unreconciled"),
             (f"M4_REC_{mth}", "P21", "M4", "E1", "M4 reconciled vs unreconciled")]
    out = []
    for s in cm.SEEDS:
        rr = []
        for A, va, B, vb, lab in pairs:
            if A == "M2_L1" and s != 42:
                continue
            r = inf.compare(A, 42 if A == "M2_L1" else s, B, 42 if B == "M2" else s, variant=va, variant_b=vb)
            r["comparison"] = lab
            rr.append(r)
        out.append(inf.grade(pd.DataFrame(rr)))
    R = pd.concat(out, ignore_index=True)
    R.to_csv(P / "test_inference.csv", index=False)
    pd.set_option("display.width", 250)
    print(Sm.round(4).to_string())
    print(R[["comparison", "seed_A", "WAPE_A", "WAPE_B", "delta", "ci_lo", "ci_hi", "p_boot_holm", "p_2way_holm",
             "grade_this_seed", "favoured"]].round(4).to_string())
    log("evaluate", {"scored_once": True, "n_models": len(new) + len(ref)})


# ------------------------------------------------------------------------------------------------ 8 reproducibility
def repro():
    import lightgbm as lgb
    from src.features.assemble import feature_columns
    from src.models.m2_lightgbm import build as m2build
    sel = json.load(open(SEL))
    D = cm.load_level()
    S, _ = hierarchy(D)
    res = {}
    mp = cm.ROOT / "models" / "M2_store_category_P21_L1"
    p = json.load(open(mp / "params.json")); rounds = p.pop("num_boost_round")
    X = m2build()
    cols = [c for c in feature_columns(X) if c != "sid"]
    from src.features.assemble import categorical_columns
    cats = [c for c in categorical_columns(X) if c in cols]
    tr = X.eval_mask & (X.origin <= 124) & (X.target_week <= 125)
    m = lgb.train(p, lgb.Dataset(X.loc[tr, cols], X.loc[tr, "y_target"], categorical_feature=cats), rounds)
    te = X[X.origin.between(125, 155)]
    F0 = pd.read_parquet(FC / "P21" / "M2_L1__seed42.parquet")
    res["M2_L1_refit_max_abs_diff"] = float(np.abs(m.predict(te[cols]).clip(0) - F0.yhat.to_numpy()).max())
    Uv = pd.read_parquet(P / "upper_ets_validation.parquet")
    U2 = ets_upper(D, [118])
    a = Uv[Uv.origin == 118].sort_values(["node", "h"]).yhat.to_numpy(); b = U2.sort_values(["node", "h"]).yhat.to_numpy()
    res["ETS_refit_max_abs_diff"] = float(np.abs(a - b).max())
    mth = sel["reconciliation"]["method"]
    Bv = pd.read_parquet(FC / "P21_validation" / "ENS21__seed42.parquet")
    Ws, _, _ = residual_W(D, S, Bv, Uv, range(113, 125))
    Ut = pd.read_parquet(P / "upper_ets_test.parquet")
    M, cols_ = _matrix(pd.read_parquet(FC / "P21" / "ENS21__seed42.parquet"), Ut, range(125, 156))
    bt = reconcile(S, G_matrix(S, Ws[mth]), M)
    F1 = to_frame(bt, cols_).merge(pd.read_parquet(FC / "P21" / f"ENS21_REC_{mth}__seed42.parquet"), on=["sid", "origin", "h"])
    res["reconciliation_recompute_max_abs_diff"] = float(np.abs(F1.yhat_x - F1.yhat_y).max())
    res["all_reproducible"] = all(v < 1e-6 for k, v in res.items() if k.endswith("diff"))
    log("repro", res)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("step"); x = a.parse_args()
    print(cm.verify_approved())
    {"check-loss": check_loss, "tune-m2": tune_m2, "ensemble": ensemble, "upper-ets": upper_ets, "recon-select": recon_select,
     "freeze": freeze, "recon-apply": recon_apply, "evaluate": evaluate, "repro": repro}[x.step]()
    print(cm.verify_approved())
