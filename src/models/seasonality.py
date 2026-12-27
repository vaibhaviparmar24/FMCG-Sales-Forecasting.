"""M6 seasonal period eligibility (frozen 5.2, C2) on each category's chain-level series (sum of the 140 stores).

For every fit window F (fold 1-3 training ends 89 / 101 / 113 and the final 125) and candidate m in {4,13,26,52}:
 (a) length  F - s + 1 >= 2m
 (b) evidence  STL(m) of the chain series y_1..F: F_S = max(0, 1 - Var(R)/Var(S+R)) >= 0.30 and ACF of y - T at
     lag m > 1.96/sqrt(n)
 (c) out-of-sample value  on the validation origins of that window (fold k: o_k..o_k+11; final: 89..124) the probe
     "LSSG causal seasonal forecast S_hat(t0+h|t0) (ETS(A,N,A) per component, 13-week refit grid, state filtering)
     + mean of the last 4 weeks of g = y - sum S" must have a WAPE >= 1% (relative) lower than the same probe
     without m. Operational (D23): candidates passing (a)+(b) form P; backward elimination drops any m whose removal
     does not raise probe WAPE by >= 1% relative, until stable. P* = what remains (may be empty).
Fallback ladder (5.2): |P*|>=2 MSTL, |P*|=1 STL, P* empty -> no decomposition ("M6 (no eligible seasonality)").
Run: python -m src.models.seasonality   -> outputs/models/seasonality_eligibility.csv / .json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf

from src.models import common as cm, lssg

CAND = (4, 13, 26, 52)
WINDOWS = {89: list(range(89, 101)), 101: list(range(101, 113)), 113: list(range(113, 125)), 125: list(range(89, 125))}


def chain_level(D: dict, start: int = 1) -> dict:
    cats = sorted(D["keys"].category_id.unique())
    YF = np.stack([np.nansum(D["YF"][D["keys"].category_id.to_numpy() == c], 0) for c in cats])
    Y = np.stack([np.nansum(np.where(np.isnan(D["Y"]), np.nan, D["Y"])[D["keys"].category_id.to_numpy() == c], 0)
                  for c in cats])
    if start > 1:
        YF[:, :start - 1] = np.nan
    return {"level": "chain", "YF": YF, "Y": YF, "s": np.full(len(cats), start), "cats": cats}


def probe_wape(Ch: dict, c: int, P, origins, F, start=1) -> float:
    y = Ch["YF"][c]
    num = den = 0.0
    for t0 in origins:
        hs = [h for h in range(1, 13) if t0 + h <= min(F + 12, cm.TRAIN_END)]
        if not hs:
            continue
        if P:
            if t0 - start + 1 < 2 * max(P):
                return np.nan                                    # (a) fails at this origin
            Cc = lssg.decompose({"YF": Ch["YF"][c:c + 1], "Y": Ch["YF"][c:c + 1], "s": np.array([start]), "level": "chain"}, P, np.array([t0]),
                                start=start, save=False, procs=1)
            r1 = lssg.first_origin(start, P, start)
            refits = [r for r in range(r1, t0 + 1, 13)]
            Shat = np.zeros(12)
            for k, m in enumerate(Cc["periods"]):
                fits = {}
                for r in refits[-1:]:                            # latest refit <= t0 (parameters from data <= r)
                    Cr = lssg.decompose({"YF": Ch["YF"][c:c + 1], "Y": Ch["YF"][c:c + 1], "s": np.array([start]), "level": "chain"}, P,
                                        np.array([r]), start=start, save=False, procs=1)
                    z = Cr["S"][0, 0, k, start - 1:r].astype(float)
                    fits[r] = lssg._fit_ets((z, m, "ANA"))[0]
                par = fits[refits[-1]]
                z = Cc["S"][0, 0, k, start - 1:t0].astype(float)
                Shat += lssg.ets_filter(z, par, m, "ANA") if par is not None else 0
            g = y[t0 - 4:t0] - Cc["S"][0, 0, :, t0 - 4:t0].sum(0)
            fc = Shat + g.mean()
        else:
            fc = np.full(12, y[t0 - 4:t0].mean())
        for h in hs:
            num += abs(y[t0 + h - 1] - fc[h - 1]); den += y[t0 + h - 1]
    return num / den


def eligibility(level="store_category", start=1, verbose=True) -> tuple[pd.DataFrame, dict]:
    D = cm.load_level(level)
    Ch = chain_level(D, start)
    rows, Pstar = [], {}
    for F, vorig in WINDOWS.items():
        for c, cat in enumerate(Ch["cats"]):
            y = Ch["YF"][c, start - 1:F]
            n = len(y)
            passed = []
            for m in CAND:
                a = n >= 2 * m
                fs = acf_m = np.nan
                b = False
                if a:
                    r = STL(y, period=m, robust=True).fit()
                    fs = max(0.0, 1 - np.var(r.resid) / np.var(r.seasonal + r.resid))
                    acf_m = acf(y - r.trend, nlags=m, fft=True)[m]
                    b = fs >= 0.30 and acf_m > 1.96 / np.sqrt(n)
                rows.append({"fit_end": F, "category_id": cat, "m": m, "n": n, "a_length": a, "F_S": fs, "acf_m": acf_m,
                             "acf_limit": 1.96 / np.sqrt(n), "b_evidence": b})
                if a and b:
                    passed.append(m)
            P = list(passed)
            changed = True
            while P and changed:
                changed = False
                full = probe_wape(Ch, c, tuple(P), vorig, F, start)
                for m in sorted(P):
                    rest = tuple(x for x in P if x != m)
                    w0 = probe_wape(Ch, c, rest, vorig, F, start)
                    gain = (w0 - full) / w0 if np.isfinite(full) and np.isfinite(w0) else -1
                    rows.append({"fit_end": F, "category_id": cat, "m": m, "c_probe_with": full, "c_probe_without": w0,
                                 "c_relative_gain": gain, "c_value": gain >= 0.01})
                    if gain < 0.01:
                        P.remove(m); changed = True
                        break
            Pstar[f"{F}|{cat}"] = sorted(P)
            if verbose:
                print(F, cat, "passed a+b:", passed, "P*:", sorted(P))
    df = pd.DataFrame(rows)
    tag = f"_{level}_start{start}"
    df.to_csv(cm.out("models", f"seasonality_eligibility{tag}.csv"), index=False)
    json.dump(Pstar, open(cm.out("models", f"seasonality_Pstar{tag}.json"), "w"), indent=1)
    return df, Pstar


if __name__ == "__main__":
    eligibility()
