"""Leakage-Safe Sample Generation (frozen methodology 5.0) for M5 / M6 and their ablations.

1. Causal decomposition D_i(t0): STL (one period) or MSTL (several) of the input-filled series y_{s_i..t0}
   (3.6 input fill; leading weeks without any earlier value take the first observed value <= t0). Cached per
   (level, period set, data start) for every origin t0 >= the complete-period origin.
2. Causal seasonal forecaster: ETS parameters re-estimated only at refit points r (first complete origin, then every
   b_E weeks), on the seasonal component of D_i(r). At origin t0 the parameters of the latest r <= t0 are used to
   FILTER the ETS state through the seasonal component of D_i(t0) (fixed parameters, no re-optimisation), giving
   S_hat(t0+h | t0). The filter reproduces statsmodels ETSModel fitted values to 1e-13 (tests/test_lssg.py).
   M5: ETS(A,A,M) on S + c, c = 1 - min(S of D_i(r)) fixed per refit (5.1). M6: ETS(A,N,A) per component (5.2).
Complete-period rule: an origin is usable only if t0 - s_i + 1 >= 2 max(P).
"""
from __future__ import annotations

import time
import warnings
from multiprocessing import Pool

import numpy as np

from src.models.common import N_WEEKS, H, out

warnings.filterwarnings("ignore")


def first_origin(s_i: int, periods, start: int = 1) -> int:
    s0 = max(s_i, start)
    return s0 - 1 + 2 * max(periods)


def _prep(yf: np.ndarray, s0: int, t0: int) -> np.ndarray:
    x = yf[s0 - 1:t0].astype(float).copy()
    if np.isnan(x).any():
        ok = ~np.isnan(x)
        x[:np.argmax(ok)] = x[ok][0]                      # leading weeks with no earlier value
        x = np.where(np.isnan(x), np.nan, x)
        for j in range(1, len(x)):                           # any later NaN (should not occur after input fill)
            if np.isnan(x[j]):
                x[j] = x[j - 1]
    return x


def _decompose_one(args):
    from statsmodels.tsa.seasonal import MSTL, STL
    yf, s0, origins, periods, robust = args
    K = len(periods)
    T = np.full((len(origins), N_WEEKS), np.nan, np.float32)
    S = np.full((len(origins), K, N_WEEKS), np.nan, np.float32)
    for j, t0 in enumerate(origins):
        if t0 < s0 - 1 + 2 * max(periods):
            continue
        x = _prep(yf, s0, t0)
        if K == 1:
            r = STL(x, period=periods[0], robust=robust).fit()
            T[j, s0 - 1:t0], S[j, 0, s0 - 1:t0] = r.trend, r.seasonal
        else:
            r = MSTL(x, periods=list(periods), stl_kwargs={"robust": robust}).fit()
            T[j, s0 - 1:t0] = r.trend
            S[j, :, s0 - 1:t0] = np.asarray(r.seasonal).T
    return T, S


def decompose(D: dict, periods, origins, start: int = 1, robust: bool = True, tag: str = "", sids=None, procs: int = 2,
              save: bool = True) -> dict:
    """Causal decompositions for every series and origin; R = y_filled - T - sum S. Cached to data/decomposition_cache."""
    from src.utils.config import ROOT
    periods = tuple(sorted(periods))
    sids = np.arange(len(D["Y"])) if sids is None else np.asarray(sids)
    origins = np.asarray(origins)
    jobs = [(D["YF"][i], max(int(D["s"][i]), start), origins, periods, robust) for i in sids]
    t = time.time()
    with Pool(procs) as pool:
        res = pool.map(_decompose_one, jobs, chunksize=4)
    T = np.stack([r[0] for r in res])
    S = np.stack([r[1] for r in res])
    YFm = D["YF"][sids][:, None, :].astype(np.float32)
    R = YFm - T - S.sum(axis=2)
    C = {"periods": periods, "origins": origins, "start": start, "sids": sids, "T": T, "S": S, "R": R,
         "seconds": time.time() - t}
    if save:
        key = f"{D['level']}_P{'-'.join(map(str, periods))}_start{start}{tag}"
        p = ROOT / "data" / "decomposition_cache" / f"{key}.npz"
        np.savez_compressed(p, **{k: v for k, v in C.items()})
        C["path"] = str(p)
    return C


def load_cache(D: dict, periods, start: int = 1, tag: str = "") -> dict:
    from src.utils.config import ROOT
    key = f"{D['level']}_P{'-'.join(map(str, sorted(periods)))}_start{start}{tag}"
    z = np.load(ROOT / "data" / "decomposition_cache" / f"{key}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files} | {"periods": tuple(z["periods"])}


# ------------------------------------------------------------------------------------------------ ETS
def _fit_ets(args):
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    z, m, kind = args
    try:
        if kind == "AAM":
            mod = ETSModel(z, error="add", trend="add", seasonal="mul", seasonal_periods=m, initialization_method="heuristic")
        else:
            mod = ETSModel(z, error="add", trend=None, seasonal="add", seasonal_periods=m, initialization_method="heuristic")
        f = mod.fit(disp=False)
        p = np.asarray(f.params, float)
        al, ga = p[0], p[-1]
        be = p[1] if kind == "AAM" else 0.0
        b0 = float(mod.initial_trend) if kind == "AAM" else 0.0
        return np.r_[al, be, ga, float(mod.initial_level), b0, np.asarray(mod.initial_seasonal, float)], True
    except Exception:
        return None, False


def ets_filter(z: np.ndarray, par: np.ndarray, m: int, kind: str, h: int = H) -> np.ndarray:
    """Run the ETS recursions with fixed parameters/initial states through z, return h-step forecasts."""
    al, be, ga, l, b = par[:5]
    q = list(par[5:5 + m])
    for t in range(len(z)):
        s0 = q[0]
        if kind == "AAM":
            e = z[t] - (l + b) * s0
            ln = l + b + al * e / s0
            b = b + be * e / s0
            sn = s0 + ga * e / ln
        else:
            e = z[t] - (l + s0)
            ln = l + al * e
            sn = s0 + ga * e
        l = ln
        q = q[1:] + [sn]
    hh = np.arange(1, h + 1)
    seas = np.array([q[(k - 1) % m] for k in hh])
    return (l + hh * b) * seas if kind == "AAM" else l + seas


def _ets_series(args):
    """All refits and per-origin filtered forecasts for one series and one component."""
    S, s0, origins, m, kind, refits = args                  # S: [nO, 156] component of D(t0) for each origin
    opos = {int(o): j for j, o in enumerate(origins)}
    fits, out_ = {}, np.full((len(origins), H), np.nan, np.float32)
    nfail = 0
    for r in refits:
        if r not in opos or np.isnan(S[opos[r], r - 1]):
            continue
        z = S[opos[r], s0 - 1:r].astype(float)
        c = 1.0 - z.min() if kind == "AAM" else 0.0
        par, ok = _fit_ets((z + c, m, kind))
        fits[r] = (par, c) if ok else None
        nfail += (not ok)
    for j, t0 in enumerate(origins):
        rs = [r for r in fits if r <= t0 and fits[r] is not None]
        if not rs or np.isnan(S[j, t0 - 1]):
            continue
        par, c = fits[max(rs)]
        z = S[j, s0 - 1:t0].astype(float)
        out_[j] = ets_filter(z + c, par, m, kind) - c
    return out_, nfail


def seasonal_forecasts(C: dict, D: dict, kind: str, b_E: int = 13, procs: int = 2) -> dict:
    """S_hat(t0+h|t0) summed over components, [n_series, n_origins, H]. NaN where the origin is not complete."""
    t = time.time()
    origins = C["origins"]
    jobs = []
    for a, i in enumerate(C["sids"]):
        s0 = max(int(D["s"][i]), int(C["start"]))
        for k, m in enumerate(C["periods"]):
            r1 = first_origin(int(D["s"][i]), C["periods"], int(C["start"]))
            refits = list(range(r1, N_WEEKS, b_E))
            jobs.append((C["S"][a, :, k, :], s0, origins, m, kind, refits))
    with Pool(procs) as pool:
        res = pool.map(_ets_series, jobs, chunksize=4)
    K = len(C["periods"])
    F = np.stack([r[0] for r in res]).reshape(len(C["sids"]), K, len(origins), H)
    return {"Shat": F.sum(axis=1), "Shat_k": F, "n_fail": int(sum(r[1] for r in res)), "seconds": time.time() - t,
            "kind": kind, "b_E": b_E}


def seasonal_naive_forecasts(C: dict) -> np.ndarray:
    """Ablation A7: repeat the last cycle of each component of D(t0)."""
    nS, nO, K, _ = C["S"].shape
    F = np.full((nS, nO, H), np.nan, np.float32)
    for j, t0 in enumerate(C["origins"]):
        acc = np.zeros((nS, H), np.float32)
        for k, m in enumerate(C["periods"]):
            idx = np.array([t0 - m + ((hh - 1) % m) for hh in range(1, H + 1)])
            acc += C["S"][:, j, k, idx]
        F[:, j] = acc
    return F
