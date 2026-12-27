"""Deep models without decomposition: M3 LSTM, M4 PatchTST and M6 = TFT.

M6 note: the 5.2 eligibility rule selected NO seasonal period for any category in any fit window
(outputs/models/seasonality_eligibility_*.csv), so by the fallback ladder M6 runs as TFT on y with S_hat = 0 and is
labelled "M6 (no eligible seasonality)" for every category (never silently replaced by STL(52)).

Training origins: 55 (full 52-week window) .. F-1; TFT training origins strided by 2 (pre-registered rule 11.3.3,
benchmark: 2.60 h projected at 50 epochs > 2 h). Validation and test origins are never strided.
Variants: E1 | A3_no_promotion | A4_no_price | A5_no_external | A1c (TFT on the STL-TFT-ETS origin set) |
          S1 (data from week 46) | S3 (product level).  M6 in E1 also trains fold models 1-2 and writes the
          out-of-fold forecasts used by M7 (5.3).
Run: python -m src.models.plain_deep --model M6 --seed 42 [--variant A4_no_price]
"""
from __future__ import annotations

import argparse

import numpy as np

from src.models import common as cm, deep, runner, tasks

QS = [0.1, 0.5, 0.9]
DROPS = {"A3_no_promotion": ("promotion_L", "promotion_K"), "A4_no_price": ("price",),
         "A5_no_external": ("external_L", "external_K")}


def build(D, model, variant, start):
    lcols = list(D["lcols"]); kdrop = []
    for g in DROPS.get(variant, ()):
        lcols = [c for c in lcols if c not in cm.GROUPS.get(g, [])]
        kdrop += [c for c in cm.GROUPS.get(g, []) if c in D["kcols"] or c == "is_holiday"]
    kw = {"lcols": lcols, "kdrop": tuple(kdrop)}
    lo = max(55, start + 51)
    mk = lambda a, b, F: tasks.drop_unlabeled(tasks.plain_samples(D, a, b, F, start, **kw))
    trA, vaA, trB = mk(lo, 112, 113), mk(113, 124, 125), mk(lo, 124, 125)
    if variant == "A1c":                                       # same origins as STL-TFT-ETS: complete-period rule
        from src.models.lssg import first_origin
        keepA = trA.t0 >= np.array([first_origin(int(D["s"][i]), (52,)) for i in trA.sid])
        keepB = trB.t0 >= np.array([first_origin(int(D["s"][i]), (52,)) for i in trB.sid])
        trA, trB = tasks.subset(trA, keepA), tasks.subset(trB, keepB)
    elif model == "M6":                                        # rule 11.3.3: training-origin stride 2
        trA = tasks.subset(trA, (trA.t0 - lo) % 2 == 0)
        trB = tasks.subset(trB, (trB.t0 - lo) % 2 == 0)
    te = tasks.plain_samples(D, 125, 155, 156, start, **kw)
    nL, nF = len(trA.lidx), len(trA.kidx) + (1 if trA.use_hol else 0) + 1
    card = D["static_card"]
    make = {"M3": lambda: deep.LSTMSeq2Seq(nL, nF, card), "M4": lambda: deep.PatchTST(),
            "M6": lambda: deep.TFT(2 + nL, nF, card)}[model]
    return trA, vaA, trB, te, make, kw, lo


def finish(df, qs):
    df["yhat"] = df.yhat_raw.clip(lower=0)
    if qs:
        df["q10"] = df.q10_raw.clip(lower=0); df["q90"] = df.q90_raw.clip(lower=0)
    return df


def run(model="M3", seed=42, variant="E1", level="store_category"):
    print(cm.verify_approved())
    start = 46 if variant == "S1" else 1
    lvl = "product" if variant == "S3" else level
    D = cm.load_level(lvl)
    trA, vaA, trB, te, make, kw, lo = build(D, model, variant, start)
    qs = QS if model == "M6" else None
    name = f"{model}_{lvl}_{variant}"
    mA, mB, info = runner.two_stage(name, make, trA, vaA, trB, seed, qs)
    F = finish(deep.forecast(mB, te, qs), qs)
    info["clipped_share"] = float((F.yhat_raw < 0).mean())
    assert cm.check_complete(F, len(D["Y"])), "incomplete forecasts"
    cm.save_forecasts(F, model + ("" if variant in ("E1", "S1", "S3") else f"_{variant}"), seed,
                      variant if variant in ("E1", "S1", "S3") else "ablations", lvl)
    V = finish(deep.forecast(mA, vaA, qs), qs)               # validation-fold-3 forecasts (for reporting)
    cm.save_forecasts(V, model + ("" if variant == "E1" else f"_{variant}"), seed, "validation_fold3", lvl)
    if model == "M6" and variant in ("E1", "S1", "S3"):     # fold models 1-2 + out-of-fold forecasts for M7
        oof = [V.assign(fold=3)]
        for k, (Fk, _) in enumerate(cm.FOLDS[:2], start=1):
            trk = tasks.drop_unlabeled(tasks.plain_samples(D, lo, Fk - 1, Fk, start, **kw))
            trk = tasks.subset(trk, (trk.t0 - lo) % 2 == 0)
            if len(trk) == 0:                                 # S1: no complete 52-week window before this fold end
                info[f"fold{k}"] = "no training origins (skipped)"
                continue
            mk_, st, done = deep.train(f"{name}/fold{k}_seed{seed}", make, trk, None, seed, epochs=info["best_epoch"], qs=qs)
            vk = tasks.plain_samples(D, Fk, Fk + 11, 125, start, **kw)
            oof.append(finish(deep.forecast(mk_, vk, qs), qs).assign(fold=k))
            info[f"fold{k}_seconds"] = st["secs"]
        import pandas as pd
        O = pd.concat(oof, ignore_index=True)
        O = O[O.origin + O.h <= 125]
        cm.save_forecasts(O, "M6_OOF", seed, "oof" if variant == "E1" else f"oof_{variant}", lvl)
        if seed == 42 and variant == "E1":                    # TFT variable-selection weights (explainability)
            save_tft_weights(mB, te, D, kw)
    cm.log_run(f"{name}/seed{seed}/summary", info)
    print(name, seed, info)
    print(cm.verify_approved())
    return info


def save_tft_weights(model, S, D, kw):
    import pandas as pd
    import torch
    model.eval()
    idx = np.random.default_rng(0).choice(len(S), min(20000, len(S)), replace=False)
    acc = {"past": [], "future": [], "static": []}
    with torch.no_grad():
        for i in range(0, len(idx), 2048):
            model(S.batch(idx[i:i + 2048]))
            for k in acc:
                acc[k].append(model.last_weights[k].numpy())
    past_names = ["y (target history)", "missing_flag_target"] + kw["lcols"]
    fut_names = [D["kcols"][j] for j in S.kidx] + (["is_holiday"] if S.use_hol else []) + ["cat_seasonal_index"]
    rows = []
    for k, names in (("past", past_names), ("future", fut_names), ("static", ["store_id", "category_id", "store_type", "store_state"])):
        w = np.concatenate(acc[k]).mean(0)
        rows += [{"block": k, "variable": n, "weight": float(v)} for n, v in zip(names, w)]
    pd.DataFrame(rows).sort_values(["block", "weight"], ascending=[True, False]).to_csv(
        cm.out("explainability", "M6_TFT_variable_selection_weights.csv"), index=False)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--model", default="M3"); a.add_argument("--seed", type=int, default=42)
    a.add_argument("--variant", default="E1")
    x = a.parse_args()
    run(x.model, x.seed, x.variant)
