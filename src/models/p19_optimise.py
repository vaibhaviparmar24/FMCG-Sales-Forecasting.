"""Phase 19 (D31) - validation-only optimisation experiments, kept separate from the frozen E1 study.

Steps (each a sub-command; nothing in E1 is overwritten; outputs under outputs/p19 and outputs/forecasts/*/P19*):
  select-deep --model M3|M6 --lr L   stage A (labels <= 113, early stopping on fold 3) with seed 42 -> fold-3 validation
                                     forecasts and validation WAPE (lr 1e-3 = existing E1 stage-A model, re-used)
  tune-m2                            LightGBM grid on fold 3 (validation WAPE), final refit of the selected config
  freeze                             writes outputs/p19/selection.json (choices made on validation data only)
  final-deep --model M3|M6 --seed S  frozen two-stage protocol with the selected learning rate (M6 + fold models 1-2)
  ensemble                           ENS = w4*M4 + w3*M3 + w2*M2, weights per seed on fold-3 validation forecasts only
  evaluate                           scores the test set ONCE for every P19 model and the references; inference
Run: python -m src.models.p19_optimise <step> [...]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models import common as cm, deep, plain_deep, runner, tasks

P = cm.ROOT / "outputs" / ("p19_smoke" if os.environ.get("SMOKE") else "p19")
P.mkdir(parents=True, exist_ok=True)
FC = cm.ROOT / "outputs" / "forecasts" / "store_category"
LRS = [1e-3, 3e-4, 1e-4]


def log(name, info):
    with open(P / "experiment_log.jsonl", "a") as f:
        f.write(json.dumps({"step": name, **info}, default=float) + "\n")
    cm.log_run(f"P19/{name}", info)


def val_wape(V: pd.DataFrame, D: dict) -> float:
    """Fold-3 validation WAPE: origins 113-124, targets <= 125, non-missing targets (common mask)."""
    V = V[V.origin.between(113, 124) & (V.origin + V.h <= 125)]
    y = D["Y"][V.sid.to_numpy(), (V.origin + V.h).to_numpy() - 1]
    ok = ~np.isnan(y)
    return float(np.abs(V.yhat.to_numpy()[ok] - y[ok]).sum() / y[ok].sum())


def lrtag(lr):
    return f"lr{lr:g}"


def build(model, D):
    return plain_deep.build(D, model, "E1", 1)              # identical samples / stride to E1


def select_deep(model, lr):
    D = cm.load_level()
    if lr == 1e-3:                                            # the existing E1 stage-A model (same config, seed 42)
        V = pd.read_parquet(FC / "validation_fold3" / f"{model}__seed42.parquet")
        info = {"model": model, "lr": lr, "val_wape": val_wape(V, D), "source": "E1 stage A (re-used, identical config)"}
    else:
        trA, vaA, trB, te, make, kw, lo = build(model, D)
        qs = plain_deep.QS if model == "M6" else None
        mA, stA, done = deep.train(f"{model}_store_category_P19_{lrtag(lr)}/foldA_seed42", make, trA, vaA, 42, qs=qs, lr=lr)
        V = plain_deep.finish(deep.forecast(mA, vaA, qs), qs)
        cm.save_forecasts(V, f"{model}_{lrtag(lr)}", 42, "P19_validation")
        info = {"model": model, "lr": lr, "val_wape": val_wape(V, D), "best_epoch": stA["best_epoch"],
                "epochs_run": stA["epoch"], "stageA_seconds": stA["secs"], "best_val_loss": stA["best"]}
    log(f"select_deep/{model}/{lrtag(lr)}", info)
    print(info)
    return info


def tune_m2():
    from src.features.assemble import categorical_columns, feature_columns
    from src.models.m2_lightgbm import PARAMS, build as m2build
    D = cm.load_level()
    X = m2build()
    cols = [c for c in feature_columns(X) if c != "sid"]
    cats = [c for c in categorical_columns(X) if c in cols]
    tr = X.eval_mask & (X.origin <= 124)
    f3_tr, f3_va = tr & (X.target_week <= 113), X.eval_mask & X.origin.between(113, 124) & (X.target_week <= 125)
    va_all = X[X.origin.between(113, 124) & (X.target_week <= 125)]
    d_tr = lgb.Dataset(X.loc[f3_tr, cols], X.loc[f3_tr, "y_target"], categorical_feature=cats, free_raw_data=False)
    d_va = lgb.Dataset(X.loc[f3_va, cols], X.loc[f3_va, "y_target"], categorical_feature=cats, reference=d_tr)
    rows, preds = [], {}
    for lr, nl, md in itertools.product([0.05, 0.02], [31, 63, 127], [100, 300]):
        p = {**PARAMS, "learning_rate": lr, "num_leaves": nl, "min_data_in_leaf": md}
        m = lgb.train(p, d_tr, 5000, valid_sets=[d_va], callbacks=[lgb.early_stopping(100, verbose=False)])
        V = va_all[["sid", "origin"]].assign(h=va_all.horizon.to_numpy(), yhat=m.predict(va_all[cols], num_iteration=m.best_iteration).clip(0))
        key = f"lr{lr}_leaves{nl}_min{md}"
        rows.append({"config": key, "learning_rate": lr, "num_leaves": nl, "min_data_in_leaf": md,
                     "best_rounds": int(m.best_iteration), "val_wape": val_wape(V, D),
                     "existing_E1_config": (lr, nl, md) == (0.05, 63, 100)})
        preds[key] = V
        print(rows[-1])
    G = pd.DataFrame(rows).sort_values("val_wape")
    G.to_csv(P / "m2_grid_validation.csv", index=False)
    best = G.iloc[0]
    cm.save_forecasts(preds[best.config], "M2", 42, "P19_validation")
    base = G[G.existing_E1_config].iloc[0]
    cm.save_forecasts(preds[base.config], "M2_E1config", 42, "P19_validation")
    p = {**PARAMS, "learning_rate": best.learning_rate, "num_leaves": int(best.num_leaves), "min_data_in_leaf": int(best.min_data_in_leaf)}
    final_tr = tr & (X.target_week <= 125)
    model = lgb.train(p, lgb.Dataset(X.loc[final_tr, cols], X.loc[final_tr, "y_target"], categorical_feature=cats), int(best.best_rounds))
    te = X[X.origin.between(125, 155)].copy()
    te["yhat_raw"] = model.predict(te[cols]); te["yhat"] = te.yhat_raw.clip(lower=0)
    F = te.rename(columns={"horizon": "h"})[["sid", "origin", "h", "yhat", "yhat_raw"]]
    assert cm.check_complete(F, 1400)
    cm.save_forecasts(F, "M2", 42, "P19")
    model.save_model(str(cm.out("..", "models", "M2_store_category_P19", "model.txt")))
    info = {"selected": best.config, "val_wape_selected": best.val_wape, "val_wape_E1_config": base.val_wape,
            "improves_validation": bool(best.val_wape < base.val_wape), "rounds": int(best.best_rounds)}
    log("tune_m2", info)
    print(info)


def freeze():
    logs = [json.loads(l) for l in open(P / "experiment_log.jsonl")]
    sel = {}
    for m in ("M3", "M6"):
        c = [r for r in logs if r["step"].startswith(f"select_deep/{m}/")]
        c = {r["lr"]: r["val_wape"] for r in c}
        best = min(c, key=c.get)
        sel[m] = {"candidates_val_wape": c, "selected_lr": best, "improves_validation": best != 1e-3,
                  "val_wape_E1_lr": c.get(1e-3), "val_wape_selected": c[best]}
    m2 = [r for r in logs if r["step"] == "tune_m2"][-1]
    sel["M2"] = m2
    sel["M7"] = {"note": "M7 = selected M6 + LightGBM corrector (parameters unchanged), frozen retention rule per seed"}
    sel["frozen_before_test_scoring"] = True
    json.dump(sel, open(P / "selection.json", "w"), indent=1, default=float)
    print(json.dumps(sel, indent=1, default=float))


def final_deep(model, seed):
    sel = json.load(open(P / "selection.json"))
    lr = sel[model]["selected_lr"]
    if lr == 1e-3:                                           # unchanged: the E1 runs are the P19 runs
        shutil.copy(FC / "E1" / f"{model}__seed{seed}.parquet", cm.out("forecasts", "store_category", "P19", f"{model}__seed{seed}.parquet"))
        shutil.copy(FC / "validation_fold3" / f"{model}__seed{seed}.parquet",
                    cm.out("forecasts", "store_category", "P19_validation", f"{model}__seed{seed}.parquet"))
        if model == "M6":
            shutil.copy(FC / "oof" / f"M6_OOF__seed{seed}.parquet", cm.out("forecasts", "store_category", "oof_P19", f"M6_OOF__seed{seed}.parquet"))
        log(f"final_deep/{model}/seed{seed}", {"lr": lr, "note": "learning rate unchanged; E1 forecasts re-used"})
        return
    D = cm.load_level()
    trA, vaA, trB, te, make, kw, lo = build(model, D)
    qs = plain_deep.QS if model == "M6" else None
    name = f"{model}_store_category_P19_{lrtag(lr)}"
    mA, mB, info = runner.two_stage(name, make, trA, vaA, trB, seed, qs, lr=lr)
    F = plain_deep.finish(deep.forecast(mB, te, qs), qs)
    assert cm.check_complete(F, 1400)
    cm.save_forecasts(F, model, seed, "P19")
    V = plain_deep.finish(deep.forecast(mA, vaA, qs), qs)
    cm.save_forecasts(V, model, seed, "P19_validation")
    info["val_wape"] = val_wape(V, D)
    if model == "M6":
        oof = [V.assign(fold=3)]
        for k, (Fk, _) in enumerate(cm.FOLDS[:2], start=1):
            trk = tasks.drop_unlabeled(tasks.plain_samples(D, lo, Fk - 1, Fk, 1, **kw))
            trk = tasks.subset(trk, (trk.t0 - lo) % 2 == 0)
            mk_, st, _ = deep.train(f"{name}/fold{k}_seed{seed}", make, trk, None, seed, epochs=info["best_epoch"], qs=qs, lr=lr)
            vk = tasks.plain_samples(D, Fk, Fk + 11, 125, 1, **kw)
            oof.append(plain_deep.finish(deep.forecast(mk_, vk, qs), qs).assign(fold=k))
        O = pd.concat(oof, ignore_index=True)
        cm.save_forecasts(O[O.origin + O.h <= 125], "M6_OOF", seed, "oof_P19")
    log(f"final_deep/{model}/seed{seed}", info)
    print(info)


def _simplex(step=0.05):
    g = np.round(np.arange(0, 1 + 1e-9, step), 2)
    return [(a, b, round(1 - a - b, 2)) for a in g for b in g if a + b <= 1 + 1e-9]


def _wape_rows(yhat, y):
    return np.abs(yhat - y).sum() / y.sum()


def ensemble():
    D = cm.load_level()
    rows, W = [], {}
    m2v = pd.read_parquet(FC / "P19_validation" / "M2__seed42.parquet")
    m2t = pd.read_parquet(FC / "P19" / "M2__seed42.parquet")
    for s in cm.SEEDS:
        V = {"M4": pd.read_parquet(FC / "validation_fold3" / f"M4__seed{s}.parquet"),
             "M3": pd.read_parquet(FC / "P19_validation" / f"M3__seed{s}.parquet"), "M2": m2v}
        key = ["sid", "origin", "h"]
        J = None
        for m, v in V.items():
            v = v[v.origin.between(113, 124) & (v.origin + v.h <= 125)][key + ["yhat"]].rename(columns={"yhat": m})
            J = v if J is None else J.merge(v, on=key)
        J["y"] = D["Y"][J.sid.to_numpy(), (J.origin + J.h).to_numpy() - 1]
        J = J[J.y.notna()]
        grid = _simplex()

        def best_w(df):
            sc = [(_wape_rows(w[0] * df.M4 + w[1] * df.M3 + w[2] * df.M2, df.y), w) for w in grid]
            return min(sc)
        wv, w = best_w(J)
        a, b = J[J.origin <= 118], J[J.origin >= 119]       # split-half honesty check
        _, wa = best_w(a)
        half = {"ens_fit_first_half_scored_second": _wape_rows(wa[0] * b.M4 + wa[1] * b.M3 + wa[2] * b.M2, b.y),
                **{f"{m}_second_half": _wape_rows(b[m], b.y) for m in ("M4", "M3", "M2")},
                "equal_weights_second_half": _wape_rows((b.M4 + b.M3 + b.M2) / 3, b.y)}
        best_single = min(half[f"{m}_second_half"] for m in ("M4", "M3", "M2"))
        info = {"seed": s, "weights_M4_M3_M2": w, "val_wape_ens_in_sample": wv,
                **{f"val_wape_{m}": _wape_rows(J[m], J.y) for m in ("M4", "M3", "M2")},
                "val_wape_equal_weights": _wape_rows((J.M4 + J.M3 + J.M2) / 3, J.y), **half,
                "split_half_improves_over_best_single": bool(half["ens_fit_first_half_scored_second"] < best_single)}
        rows.append(info)
        T = {"M4": pd.read_parquet(FC / "E1" / f"M4__seed{s}.parquet"),
             "M3": pd.read_parquet(FC / "P19" / f"M3__seed{s}.parquet"), "M2": m2t}
        K = None
        for m, t in T.items():
            t = t[key + ["yhat"]].rename(columns={"yhat": m})
            K = t if K is None else K.merge(t, on=key)
        for name, ww in (("ENS_M4_M3_M2", w), ("ENS_equal_reference", (1 / 3, 1 / 3, 1 / 3))):
            E = K[key].copy()
            E["yhat"] = (ww[0] * K.M4 + ww[1] * K.M3 + ww[2] * K.M2).clip(lower=0)
            assert cm.check_complete(E, 1400)
            cm.save_forecasts(E, name, s, "P19")
        log(f"ensemble/seed{s}", info)
        print(info)
    pd.DataFrame(rows).to_csv(P / "ensemble_validation.csv", index=False)


def evaluate():
    """Score the test set once, after selection.json is frozen."""
    from src.evaluation import inference as inf, metrics as ev
    assert json.load(open(P / "selection.json"))["frozen_before_test_scoring"]
    refs = [("M1", 0, "E1"), ("M5", None, "E1"), ("M4", None, "E1"), ("M2", None, "E1"), ("M3", None, "E1"), ("M6", None, "E1"),
            ("M7", None, "E1")]
    p19 = [("M2", None, "P19"), ("M3", None, "P19"), ("M6", None, "P19"), ("M7", None, "P19"),
           ("ENS_M4_M3_M2", None, "P19"), ("ENS_equal_reference", None, "P19")]
    rows = []
    for m, s, var in refs + p19:
        seeds = [s] if s is not None else sorted({int(f.stem.split("seed")[1]) for f in (FC / var).glob(f"{m}__seed*.parquet")})
        for sd in seeds:
            t = ev.all_metrics(m, sd, var)
            t = t[t.view.isin(["B", "fixed_origin_125", "B1"])]
            t["label"] = f"{m} ({'P19 tuned' if var == 'P19' else 'E1 original'})"
            rows.append(t)
    T = pd.concat(rows, ignore_index=True)
    T.to_csv(P / "test_metrics_all.csv", index=False)
    cols = ["WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "MAPE_excluded_zero_share", "Bias"]
    g = T[T.view == "B"].groupby("label")
    S = g[cols].mean().join(g.WAPE.std().rename("WAPE_sd")).join(g.seed.nunique().rename("n_seeds")).sort_values("WAPE")
    S.reset_index().to_csv(P / "test_summary.csv", index=False)
    print(S.round(4).to_string())
    inf_rows = []
    for s in cm.SEEDS:
        comp = [("M4", s, "E1"), ("M3", s, "P19"), ("M2", 42, "P19"), ("M3", s, "E1"), ("M2", 42, "E1"), ("M6", s, "P19"),
                ("M7", s, "P19"), ("M5", s, "E1"), ("M1", 0, "E1")]
        rr = []
        for B, sb, vb in comp:
            r = inf.compare("ENS_M4_M3_M2", s, B, sb, variant="P19", variant_b=vb)
            r["B"] = f"{B} ({vb})"
            rr.append(r)
        inf_rows.append(inf.grade(pd.DataFrame(rr)))
    R = pd.concat(inf_rows, ignore_index=True)
    R.to_csv(P / "ensemble_inference.csv", index=False)
    print(R[["seed_A", "B", "WAPE_A", "WAPE_B", "delta", "ci_lo", "ci_hi", "p_boot_holm", "p_2way_holm", "grade_this_seed",
             "favoured"]].round(4).to_string())


def compare_tuned():
    """Tuned (P19) vs original (E1) version of the same model, same seed (no decision depends on this)."""
    from src.evaluation import inference as inf
    rows = []
    for m, seeds in (("M3", cm.SEEDS), ("M2", [42])):
        for s in seeds:
            r = inf.compare(m, s, m, s, variant="P19", variant_b="E1")
            r["A"], r["B"] = f"{m} (P19)", f"{m} (E1)"
            rows.append(r)
    R = inf.grade(pd.DataFrame(rows))
    R.to_csv(P / "tuned_vs_original_inference.csv", index=False)
    print(R[["A", "seed_A", "WAPE_A", "WAPE_B", "delta", "ci_lo", "ci_hi", "p_boot_holm", "p_2way_holm", "grade_this_seed",
             "favoured"]].round(4).to_string())


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("step"); a.add_argument("--model"); a.add_argument("--lr", type=float); a.add_argument("--seed", type=int)
    x = a.parse_args()
    print(cm.verify_approved())
    {"select-deep": lambda: select_deep(x.model, x.lr), "tune-m2": tune_m2, "freeze": freeze,
     "final-deep": lambda: final_deep(x.model, x.seed), "ensemble": ensemble, "evaluate": evaluate, "compare-tuned": compare_tuned}[x.step]()
    print(cm.verify_approved())
