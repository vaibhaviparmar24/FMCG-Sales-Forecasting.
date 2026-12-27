"""Phase 8 step 1 - store x product zero-sales patterns (descriptive statistics; no model is trained).

Frozen methodology v5, Sections 5.4 and 7.1, with the approved operational clarifications D16-D21 and deviation D22
(`reports/deviations_log.md`). Reads approved Phase 5 files only; writes to outputs/product_analysis/.

Week types (D16, plan section 2.0):
    PA pre-activity          no panel row          excluded from everything
    IN possible interruption zclass 5              not a zero, not active; breaks runs; makes windows incomplete
    MI missing / uncertain   zclass 3, 4 (y = NaN) never a zero; breaks runs (frozen); makes windows incomplete
    Z  zero-sales week       zclass 2              the ONLY week type counted as a zero
    NZ non-zero week         zclass 0, 1 (y > 0)   class 1 = lower bound

Run:  python -m src.analysis.product_patterns
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from src.utils.config import ROOT, load_config, week_start

PA, IN, MI, Z, NZ = 0, 1, 2, 3, 4                      # week-type codes in the dense arrays
TYPE_NAMES = {PA: "pre_activity", IN: "possible_interruption", MI: "missing_uncertain", Z: "zero", NZ: "nonzero"}
N_WEEKS = 156
RAMP_END = 45                                          # ramp-up = weeks 1-45 (frozen 3.1)

# Frozen thresholds of methodology 7.1 that are not in configs/config.yaml (copied verbatim, not tuned)
ADI_CUT, CV2_CUT = 1.32, 0.49                          # Syntetos-Boylan
SEASONAL_SHARE = 0.40                                  # seasonal demand: peak-quarter share > 0.40 in both years
DISCONTINUATION_MULT = 3.0                             # k > 3 x ADI
SPIKE_IQR_MULT = 3.0                                   # units > Q3 + 3 IQR
SPIKE_MIN_NZ = 4                                       # D16/plan 2.0: fewer than 4 NZ weeks -> spike not evaluated
YEARS = {2024: (46, 97), 2025: (98, 149)}              # full calendar years by week start (verified in plan 0)
MK_WINDOW = (49, 156)                                  # 27 non-overlapping 4-week blocks (frozen 7.1)


def out_dir(cfg: dict):
    d = ROOT / cfg["paths"]["outputs"] / "product_analysis"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d


def week_quarter() -> np.ndarray:
    """Quarter (1-4) of each week 1..156 by the month of its Sunday start date (D17)."""
    cfg = load_config()
    return np.array([(week_start(w, cfg).month - 1) // 3 + 1 for w in range(1, N_WEEKS + 1)], dtype=np.int8)


def week_year() -> np.ndarray:
    cfg = load_config()
    return np.array([week_start(w, cfg).year for w in range(1, N_WEEKS + 1)], dtype=np.int16)


# ----------------------------------------------------------------------------------------------------------
# Dense arrays
# ----------------------------------------------------------------------------------------------------------
def load_dense(cfg: dict) -> dict:
    """Approved store x product panel -> dense (pairs x 156) arrays. Pairs sorted by (store_id, product_id)."""
    proc = ROOT / cfg["paths"]["processed"]
    p = pd.read_parquet(proc / "panel_store_product.parquet",
                        columns=["store_id", "product_id", "week", "y_obs", "zclass", "k_missing_item_orders"])
    p["store_id"] = p.store_id.astype(str)
    p["product_id"] = p.product_id.astype(str)
    keys = p[["store_id", "product_id"]].drop_duplicates().sort_values(["store_id", "product_id"]).reset_index(drop=True)
    keys["pair"] = np.arange(len(keys))
    p = p.merge(keys, on=["store_id", "product_id"], how="left")
    n = len(keys)
    T = np.full((n, N_WEEKS), PA, dtype=np.int8)
    Y = np.full((n, N_WEEKS), np.nan)
    K = np.zeros((n, N_WEEKS), dtype=np.int32)
    r, c = p.pair.to_numpy(), p.week.to_numpy().astype(int) - 1
    zc = p.zclass.to_numpy()
    t = np.select([zc == 5, np.isin(zc, (3, 4)), zc == 2, np.isin(zc, (0, 1))], [IN, MI, Z, NZ], default=-1)
    assert (t >= 0).all(), "unexpected zclass value"
    T[r, c] = t
    yv = p.y_obs.to_numpy().astype(float)
    yv[np.isin(zc, (3, 4))] = np.nan                   # missing is never a zero
    Y[r, c] = yv
    K[r, c] = p.k_missing_item_orders.to_numpy()
    LB = np.zeros((n, N_WEEKS), dtype=bool)
    LB[r, c] = zc == 1
    assert np.all(Y[T == NZ] > 0) and np.all(Y[T == Z] == 0) and np.all(Y[T == IN] == 0)
    dp = pd.read_parquet(ROOT / cfg["paths"]["interim"] / "dim_product.parquet")[["product_id", "category_id"]]
    keys = keys.merge(dp.astype(str), on="product_id", how="left")
    return {"keys": keys, "T": T, "Y": Y, "K": K, "LB": LB}


# ----------------------------------------------------------------------------------------------------------
# 2.1 Pair profile
# ----------------------------------------------------------------------------------------------------------
def _cnt(mask: np.ndarray, cols: slice | None = None) -> np.ndarray:
    return (mask if cols is None else mask[:, cols]).sum(axis=1)


def pair_profile(d: dict) -> pd.DataFrame:
    T, Y, LB = d["T"], d["Y"], d["LB"]
    isZ, isNZ, isMI, isIN, isPA = T == Z, T == NZ, T == MI, T == IN, T == PA
    ev = isZ | isNZ
    prof = d["keys"].copy()
    prof["first_active_week"] = (~isPA).argmax(axis=1) + 1
    prof["rows"] = _cnt(~isPA)
    prof["active_weeks"] = _cnt(isZ | isNZ | isMI)
    prof["evaluable_weeks"] = _cnt(ev)
    prof["zero_weeks"] = _cnt(isZ)
    prof["nonzero_weeks"] = _cnt(isNZ)
    prof["missing_weeks"] = _cnt(isMI)
    prof["interruption_weeks"] = _cnt(isIN)
    prof["lower_bound_weeks"] = _cnt(LB)
    with np.errstate(divide="ignore", invalid="ignore"):
        prof["zero_sales_pct"] = 100 * prof.zero_weeks / prof.evaluable_weeks
        ramp, post = slice(0, RAMP_END), slice(RAMP_END, N_WEEKS)
        prof["zero_sales_pct_rampup"] = 100 * _cnt(isZ, ramp) / _cnt(ev, ramp)
        prof["zero_sales_pct_postramp"] = 100 * _cnt(isZ, post) / _cnt(ev, post)
        yev = np.where(ev, Y, 0.0)
        prof["total_units"] = yev.sum(axis=1)
        prof["mean_units_evaluable"] = prof.total_units / prof.evaluable_weeks
        ynz = np.where(isNZ, Y, np.nan)
        mean_nz = np.nanmean(ynz, axis=1)
        prof["mean_nz"] = mean_nz
        prof["ADI"] = np.where(prof.nonzero_weeks > 0, prof.evaluable_weeks / prof.nonzero_weeks, np.nan)
        prof["CV2"] = np.where(prof.nonzero_weeks >= 2, np.nanvar(ynz, axis=1, ddof=0) / mean_nz ** 2, np.nan)
        prof["ADI_sens_incl_interruption"] = np.where(
            prof.nonzero_weeks > 0, (prof.evaluable_weeks + prof.interruption_weeks) / prof.nonzero_weeks, np.nan)
    prof["demand_class"] = demand_class(prof.ADI, prof.CV2)
    prof["demand_class_sens"] = demand_class(prof.ADI_sens_incl_interruption, prof.CV2)
    prof = prof.join(quarter_profile(T, Y))
    return prof


def demand_class(adi: pd.Series, cv2: pd.Series) -> np.ndarray:
    a, c = adi.to_numpy(), cv2.to_numpy()
    out = np.select([(a <= ADI_CUT) & (c <= CV2_CUT), (a <= ADI_CUT) & (c > CV2_CUT),
                     (a > ADI_CUT) & (c <= CV2_CUT), (a > ADI_CUT) & (c > CV2_CUT)],
                    ["smooth", "erratic", "intermittent", "lumpy"], default="not classifiable")
    return out


def quarter_profile(T: np.ndarray, Y: np.ndarray) -> pd.DataFrame:
    """Quarter shares per full year, peak quarter / seasonal demand, low quarter (Q1 decision, D17)."""
    q = week_quarter()
    ev = (T == Z) | (T == NZ)
    yev = np.where(ev, Y, 0.0)
    cols, units = {}, {}
    for yr, (a, b) in YEARS.items():
        sl = slice(a - 1, b)
        tot = yev[:, sl].sum(axis=1)
        for k in (1, 2, 3, 4):
            m = np.zeros(N_WEEKS, dtype=bool)
            m[a - 1:b] = q[a - 1:b] == k
            u = yev[:, m].sum(axis=1)
            units[(yr, k)] = u
            with np.errstate(divide="ignore", invalid="ignore"):
                cols[f"q_share_{yr}_Q{k}"] = np.where(tot > 0, u / tot, np.nan)
            cols[f"missing_weeks_{yr}_Q{k}"] = ((T == MI) | (T == IN))[:, m].sum(axis=1)
        units[(yr, "tot")] = tot
    df = pd.DataFrame(cols)
    zero_year = (units[(2024, "tot")] == 0) | (units[(2025, "tot")] == 0)
    # Peak quarter: highest pooled 2024+2025 share (= pooled units / pooled total). Ties -> not evaluable.
    pooled = np.stack([units[(2024, k)] + units[(2025, k)] for k in (1, 2, 3, 4)], axis=1)
    mx = pooled.max(axis=1, keepdims=True)
    peak_tie = (pooled == mx).sum(axis=1) > 1
    peak = pooled.argmax(axis=1) + 1
    share24 = np.stack([df[f"q_share_2024_Q{k}"] for k in (1, 2, 3, 4)], axis=1)
    share25 = np.stack([df[f"q_share_2025_Q{k}"] for k in (1, 2, 3, 4)], axis=1)
    idx = np.arange(len(df))
    peak_status = np.where(zero_year, "not_evaluable_zero_year", np.where(peak_tie, "not_evaluable_tie", "evaluable"))
    seasonal = (share24[idx, peak - 1] > SEASONAL_SHARE) & (share25[idx, peak - 1] > SEASONAL_SHARE)
    df["peak_quarter"] = np.where(peak_status == "evaluable", peak, 0).astype(np.int8)
    df["peak_status"] = peak_status
    df["seasonal_demand"] = np.where(peak_status == "evaluable", np.where(seasonal, "yes", "no"), "not evaluable")
    # Low quarter: the single lowest quarter in 2024 must equal the single lowest quarter in 2025 (integer units).
    low, tie = {}, np.zeros(len(df), dtype=bool)
    for yr in YEARS:
        u = np.stack([units[(yr, k)] for k in (1, 2, 3, 4)], axis=1)
        mn = u.min(axis=1, keepdims=True)
        tie |= (u == mn).sum(axis=1) > 1
        low[yr] = u.argmin(axis=1) + 1
    same = low[2024] == low[2025]
    status = np.where(zero_year, "not_evaluable_zero_year",
                      np.where(tie, "not_evaluable_tie", np.where(same, "evaluable", "no_common_low_quarter")))
    df["low_quarter"] = np.where(status == "evaluable", low[2024], 0).astype(np.int8)
    df["low_quarter_status"] = status
    return df


# ----------------------------------------------------------------------------------------------------------
# 2.2 Exact longest-zero-run test
# ----------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def n_arrangements_below(n0: int, n1: int, L: int) -> int:
    """N_{<L}: arrangements of n0 zeros and n1 non-zeros with every zero run shorter than L (exact integers)."""
    if L <= 0:
        return 0
    return sum((-1) ** j * math.comb(n1 + 1, j) * math.comb(n0 - j * L + n1, n1) for j in range(n0 // L + 1))


@lru_cache(maxsize=None)
def p_longest_run(n0: int, n1: int, L: int) -> float:
    """p_run = P(longest zero run >= L) under the permutation null (frozen 5.4)."""
    if L <= 0:
        return 1.0
    from fractions import Fraction
    return float(1 - Fraction(n_arrangements_below(n0, n1, L), math.comb(n0 + n1, n1)))


def longest_runs(isz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Longest run of True per row, its earliest end column, and the number of runs of that length."""
    n, m = isz.shape
    run = np.zeros(n, dtype=np.int32)
    best = np.zeros(n, dtype=np.int32)
    best_end = np.full(n, -1, dtype=np.int32)
    runs_at = np.zeros((n, m), dtype=np.int32)            # run length at each column
    for t in range(m):
        run = np.where(isz[:, t], run + 1, 0)
        runs_at[:, t] = run
        upd = run > best
        best = np.where(upd, run, best)
        best_end = np.where(upd, t, best_end)
    ends = isz & ~np.concatenate([isz[:, 1:], np.zeros((n, 1), bool)], axis=1)
    n_at_max = (ends & (runs_at == best[:, None]) & (best[:, None] > 0)).sum(axis=1)
    return best, best_end, n_at_max


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (frozen 5.4); NaN entries are not tested and stay NaN."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    m = ok.sum()
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.minimum(q, 1.0)
    out[ok] = res
    return out


def zero_run_tests(d: dict, cfg: dict) -> pd.DataFrame:
    za = cfg["zero_sales_analysis"]
    lo, hi = za["post_ramp_weeks"]
    T = d["T"][:, lo - 1:hi]
    isZ = T == Z
    brk_nz, brk_mi, brk_in = (T == NZ).sum(1), (T == MI).sum(1), (T == IN).sum(1)
    n_pa = (T == PA).sum(1)
    n0 = isZ.sum(1)
    n1 = brk_nz + brk_mi + brk_in                      # MI (frozen) and IN are run breaks, like non-zero weeks
    n = n0 + n1
    L, end, n_at_max = longest_runs(isZ)
    miss_share = (brk_mi) / np.maximum(n, 1)
    tested = (miss_share <= za["max_missing_share_for_run_test"]) & (n0 > 0) & (n_pa == 0)
    reason = np.where(n_pa > 0, "pre-activity weeks in window",
                      np.where(miss_share > za["max_missing_share_for_run_test"], "missing share > 10% (insufficient evidence)",
                               np.where(n0 == 0, "no zero weeks", "")))
    p = np.array([p_longest_run(int(a), int(b), int(c)) if t else np.nan
                  for a, b, c, t in zip(n0, n1, L, tested)])
    q = bh(p)
    df = d["keys"][["store_id", "product_id", "category_id"]].copy()
    df["n"], df["n0"], df["n_nonzero"], df["n_missing"], df["n_interruption"], df["n1"] = n, n0, brk_nz, brk_mi, brk_in, n1
    df["longest_run"] = L
    df["run_end_week"] = np.where(L > 0, end + lo, 0)
    df["run_start_week"] = np.where(L > 0, df.run_end_week - L + 1, 0)
    df["n_runs_at_max"] = n_at_max
    df["p_run"], df["q_bh"] = p, q
    df["tested"], df["not_tested_reason"] = tested, reason
    df["unusual_run_alert"] = tested & (q < za["fdr_q"])
    return df


# ----------------------------------------------------------------------------------------------------------
# 2.3 Mann-Kendall with the Hamed-Rao correction
# ----------------------------------------------------------------------------------------------------------
def block_totals(T: np.ndarray, Y: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Non-overlapping 4-week blocks over weeks 49-156. Scaled by 4/#evaluable if >= 3 of 4 evaluable, else NaN."""
    a, b = MK_WINDOW
    bw = cfg["zero_sales_analysis"]["mk_block_weeks"]
    Tw, Yw = T[:, a - 1:b], Y[:, a - 1:b]
    nb = (b - a + 1) // bw
    ev = ((Tw == Z) | (Tw == NZ)).reshape(len(T), nb, bw)
    yy = np.where((Tw == Z) | (Tw == NZ), Yw, 0.0).reshape(len(T), nb, bw)
    cnt = ev.sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        tot = np.where(cnt >= bw - 1, yy.sum(axis=2) * bw / cnt, np.nan)
    nz_weeks = (Tw == NZ).sum(axis=1)
    return tot, cnt < bw, nz_weeks                     # totals, scaled-or-missing marker, NZ weeks in window


def sen_slope(x: np.ndarray, t: np.ndarray) -> float:
    i, j = np.triu_indices(len(x), 1)
    return float(np.median((x[j] - x[i]) / (t[j] - t[i])))


def mk_hamed_rao(x: np.ndarray, t: np.ndarray | None = None, alpha: float = 0.05) -> dict:
    """Mann-Kendall S, tie-corrected Var(S), Hamed-Rao n/n*, Z, two-sided p, Sen slope (frozen 5.4 with D22).
    D22 (approved deviation): the factor used is n/n*_used = max(1, n/n*_raw), so the correction can only inflate
    Var(S); Var*(S) = Var(S) * n/n*_used > 0. Both factors are returned.
    x: block totals in time order (missing blocks already removed); t: their block indices (for Sen slope)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    t = np.arange(n, dtype=float) if t is None else np.asarray(t, dtype=float)
    i, j = np.triu_indices(n, 1)
    S = float(np.sign(x[j] - x[i]).sum())
    _, ties = np.unique(x, return_counts=True)
    var_s = (n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18.0
    slope = sen_slope(x, t)
    detr = x - slope * t
    r = rankdata(detr)
    rc = r - r.mean()
    den = np.sum(rc ** 2)
    k = np.arange(1, n)
    rho = np.array([np.sum(rc[:n - kk] * rc[kk:]) / den for kk in k]) if den > 0 else np.zeros(n - 1)
    lim = norm.ppf(1 - alpha / 2) / math.sqrt(n)
    rho_sig = np.where(np.abs(rho) > lim, rho, 0.0)
    ratio_raw = float(1 + 2 / (n * (n - 1) * (n - 2)) * np.sum((n - k) * (n - k - 1) * (n - k - 2) * rho_sig))
    ratio_used = max(1.0, ratio_raw)                                  # D22 floor
    var_star = var_s * ratio_used
    if var_star <= 0:                                                 # only possible if Var(S) = 0 (all values tied)
        Zs, p = np.nan, np.nan
    else:
        Zs = (S - np.sign(S)) / math.sqrt(var_star)
        p = 2 * (1 - norm.cdf(abs(Zs)))
    return {"S": S, "var_S": var_s, "n_over_nstar_raw": ratio_raw, "n_over_nstar_used": ratio_used, "Z": Zs, "p": p,
            "sen_slope": slope, "n_sig_lags": int((rho_sig != 0).sum())}


def trend_tests(T: np.ndarray, Y: np.ndarray, ids: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    za = cfg["zero_sales_analysis"]
    tot, partial, nzw = block_totals(T, Y, cfg)
    rows = []
    for r in range(len(T)):
        x = tot[r]
        ok = ~np.isnan(x)
        nb = int(ok.sum())
        eligible = nb >= za["mk_min_blocks"] and nzw[r] >= za["mk_min_nonzero_weeks"]
        reason = "" if eligible else ("< 20 non-missing blocks" if nb < za["mk_min_blocks"] else "< 10 non-zero weeks in 49-156")
        res = mk_hamed_rao(x[ok], np.flatnonzero(ok)) if eligible else {}
        rows.append({"eligible": eligible, "ineligible_reason": reason, "n_blocks": nb,
                     "n_scaled_blocks": int((partial[r] & ok).sum()), "nonzero_weeks_49_156": int(nzw[r]),
                     **{k: res.get(k, np.nan) for k in ("S", "var_S", "n_over_nstar_raw", "n_over_nstar_used", "Z", "p", "sen_slope", "n_sig_lags")}})
    df = pd.concat([ids.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    df["variance_defined"] = df.eligible & df.p.notna()
    df["q_bh"] = bh(np.where(df.variance_defined, df.p, np.nan))
    df["declining"] = df.variance_defined & (df.q_bh < za["fdr_q"]) & (df.sen_slope < 0)
    return df


def product_dense(cfg: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    pp = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "panel_product.parquet",
                         columns=["product_id", "week", "y_obs", "zclass"])
    pp["product_id"] = pp.product_id.astype(str)
    prods = np.sort(pp.product_id.unique())
    pos = {p: i for i, p in enumerate(prods)}
    T = np.full((len(prods), N_WEEKS), PA, dtype=np.int8)
    Y = np.full((len(prods), N_WEEKS), np.nan)
    r, c, zc = pp.product_id.map(pos).to_numpy(), pp.week.to_numpy().astype(int) - 1, pp.zclass.to_numpy()
    T[r, c] = np.select([zc == 5, np.isin(zc, (3, 4)), zc == 2, np.isin(zc, (0, 1))], [IN, MI, Z, NZ], default=-1)
    yv = pp.y_obs.to_numpy().astype(float)
    yv[np.isin(zc, (3, 4))] = np.nan
    Y[r, c] = yv
    assert (T >= 0).all()
    dp = pd.read_parquet(ROOT / cfg["paths"]["interim"] / "dim_product.parquet")[["product_id", "category_id"]].astype(str)
    ids = pd.DataFrame({"product_id": prods}).merge(dp, on="product_id", how="left")
    return ids, T, Y


# ----------------------------------------------------------------------------------------------------------
# 2.4 Heuristic flags (implemented on arrays so that the calibration reuses exactly the same code)
# ----------------------------------------------------------------------------------------------------------
def drop_flags(T: np.ndarray, Y: np.ndarray, cfg: dict) -> dict:
    """Pair sudden drop at week t (columns t-15..t all evaluable): S_prev >= 4 and S_now < 0.40 * S_prev."""
    pd_ = cfg["zero_sales_analysis"]["pair_drop"]
    ev = (T == Z) | (T == NZ)
    yy = np.where(ev, Y, 0.0)
    cy = np.concatenate([np.zeros((len(T), 1)), np.cumsum(yy, axis=1)], axis=1)
    ce = np.concatenate([np.zeros((len(T), 1), dtype=np.int32), np.cumsum(ev, axis=1)], axis=1)
    flag = np.zeros(T.shape, dtype=bool)
    s_now = np.full(T.shape, np.nan)
    s_prev = np.full(T.shape, np.nan)
    for c in range(15, N_WEEKS):                       # column c = week c+1; needs weeks c-14 .. c+1
        full = (ce[:, c + 1] - ce[:, c - 15]) == 16
        now = cy[:, c + 1] - cy[:, c - 7]
        prev = cy[:, c - 7] - cy[:, c - 15]
        s_now[:, c] = np.where(full, now, np.nan)
        s_prev[:, c] = np.where(full, prev, np.nan)
        flag[:, c] = full & (prev >= pd_["min_prev_units"]) & (now < pd_["ratio_8w"] * prev)
    return {"flag": flag, "s_now": s_now, "s_prev": s_prev}


def discontinuation(T: np.ndarray, adi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trailing run of Z weeks ending at week 156 (MI, IN, NZ stop it); flag when k > 3 x ADI."""
    isz = T == Z
    k = np.zeros(len(T), dtype=np.int32)
    alive = np.ones(len(T), dtype=bool)
    for c in range(N_WEEKS - 1, -1, -1):
        alive &= isz[:, c]
        k += alive
    flag = (k > 0) & (k > DISCONTINUATION_MULT * adi)
    return k, flag


def adi_from_types(T: np.ndarray) -> np.ndarray:
    nz = (T == NZ).sum(1)
    ev = ((T == Z) | (T == NZ)).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(nz > 0, ev / nz, np.nan)


def spike_flags(T: np.ndarray, Y: np.ndarray) -> dict:
    """Spike: NZ week with units > Q3 + 3*IQR of the pair's NZ units (numpy linear percentiles); >= 4 NZ weeks."""
    ynz = np.where(T == NZ, Y, np.nan)
    nnz = (T == NZ).sum(1)
    q1 = np.nanpercentile(ynz, 25, axis=1)
    q3 = np.nanpercentile(ynz, 75, axis=1)
    thr = q3 + SPIKE_IQR_MULT * (q3 - q1)
    ok = nnz >= SPIKE_MIN_NZ
    flag = (T == NZ) & ok[:, None] & (Y > thr[:, None])
    return {"flag": flag, "Q3": q3, "IQR": q3 - q1, "threshold": thr, "evaluated": ok}


def episodes(flag: np.ndarray) -> list[tuple[int, int, int]]:
    """(pair, onset_col, end_col) for each run of consecutive flagged columns."""
    out = []
    padded = np.concatenate([np.zeros((len(flag), 1), bool), flag, np.zeros((len(flag), 1), bool)], axis=1)
    diff = np.diff(padded.astype(np.int8), axis=1)
    for r, c in zip(*np.nonzero(diff == 1)):
        e = np.flatnonzero(diff[r, c:] == -1)[0] + c - 1
        out.append((int(r), int(c), int(e)))
    return out


def period_of(week) -> np.ndarray:
    return np.where(np.asarray(week) <= RAMP_END, "ramp_up", "post_ramp")


def split_of(week, cfg) -> np.ndarray:
    return np.where(np.asarray(week) <= cfg["calendar"]["train_weeks"][1], "train", "test")


def flag_tables(d: dict, prof: pd.DataFrame, cfg: dict) -> dict:
    T, Y, LB, keys = d["T"], d["Y"], d["LB"], d["keys"]
    dr = drop_flags(T, Y, cfg)
    r, c = np.nonzero(dr["flag"])
    eps = episodes(dr["flag"])
    ep_id = np.zeros(T.shape, dtype=np.int32)
    ep_rows = []
    for i, (pr, a, b) in enumerate(eps, start=1):
        ep_id[pr, a:b + 1] = i
        ep_rows.append({"episode_id": i, "store_id": keys.store_id[pr], "product_id": keys.product_id[pr],
                        "onset_week": a + 1, "end_week": b + 1, "n_flag_weeks": b - a + 1})
    lbw = np.array([LB[pr, cc - 15:cc + 1].sum() for pr, cc in zip(r, c)], dtype=int)
    drops = pd.DataFrame({"store_id": keys.store_id.to_numpy()[r], "product_id": keys.product_id.to_numpy()[r],
                          "week": c + 1, "S_now": dr["s_now"][r, c], "S_prev": dr["s_prev"][r, c]})
    drops["ratio"] = drops.S_now / drops.S_prev
    drops["episode_id"] = ep_id[r, c]
    drops["lower_bound_weeks_in_window"] = lbw
    drops.insert(3, "period", period_of(drops.week))
    drops.insert(4, "split", split_of(drops.week, cfg))
    ep = pd.DataFrame(ep_rows, columns=["episode_id", "store_id", "product_id", "onset_week", "end_week", "n_flag_weeks"])
    ep["period"], ep["split"] = period_of(ep.onset_week), split_of(ep.onset_week, cfg)

    k, dflag = discontinuation(T, prof.ADI.to_numpy())
    disc = keys.loc[dflag, ["store_id", "product_id"]].copy()
    disc["trailing_zero_run"] = k[dflag]
    disc["run_start_week"] = N_WEEKS - k[dflag] + 1
    disc["ADI"] = prof.ADI.to_numpy()[dflag]
    disc["threshold_3xADI"] = DISCONTINUATION_MULT * disc.ADI
    disc["period"] = period_of(disc.run_start_week)

    sp = spike_flags(T, Y)
    r2, c2 = np.nonzero(sp["flag"])
    spikes = pd.DataFrame({"store_id": keys.store_id.to_numpy()[r2], "product_id": keys.product_id.to_numpy()[r2],
                           "week": c2 + 1, "units": Y[r2, c2], "Q3": sp["Q3"][r2], "IQR": sp["IQR"][r2],
                           "threshold": sp["threshold"][r2], "lower_bound": LB[r2, c2]})
    spikes.insert(3, "period", period_of(spikes.week))
    spikes.insert(4, "split", split_of(spikes.week, cfg))
    return {"drops": drops, "episodes": ep, "discontinuation": disc, "spikes": spikes,
            "trailing_k": k, "spike_evaluated": sp["evaluated"]}


# ----------------------------------------------------------------------------------------------------------
def run(cfg: dict | None = None, verbose: bool = True) -> dict:
    cfg = cfg or load_config()
    od = out_dir(cfg)
    d = load_dense(cfg)
    prof = pair_profile(d)
    zr = zero_run_tests(d, cfg)
    tp = trend_tests(d["T"], d["Y"], d["keys"][["store_id", "product_id", "category_id"]], cfg)
    pids, PT, PY = product_dense(cfg)
    lc = trend_tests(PT, PY, pids, cfg)
    ft = flag_tables(d, prof, cfg)
    prof.to_parquet(od / "pair_profile.parquet", index=False)
    prof.to_csv(od / "pair_profile.csv", index=False)
    zr.to_csv(od / "zero_run_tests.csv", index=False)
    tp.to_csv(od / "trend_tests_pairs.csv", index=False)
    lc.to_csv(od / "product_lifecycle_tests.csv", index=False)
    ft["drops"].to_csv(od / "pair_sudden_drop_flags.csv", index=False)
    ft["episodes"].to_csv(od / "pair_drop_episodes.csv", index=False)
    ft["discontinuation"].to_csv(od / "discontinuation_signals.csv", index=False)
    ft["spikes"].to_csv(od / "spike_flags.csv", index=False)
    if verbose:
        print("Pairs:", len(prof), "| demand classes:", prof.demand_class.value_counts().to_dict())
        print("Zero-run tests:", int(zr.tested.sum()), "tested;", int(zr.unusual_run_alert.sum()), "alerts (BH 5%)")
        print("MK pairs:", int(tp.eligible.sum()), "eligible;", int(tp.declining.sum()), "declining")
        print("Product lifecycle:", int(lc.eligible.sum()), "eligible;", int(lc.declining.sum()), "declining")
        print("Drop flag-weeks:", len(ft["drops"]), "episodes:", len(ft["episodes"]),
              "| discontinuation:", len(ft["discontinuation"]), "| spikes:", len(ft["spikes"]))
    return {"dense": d, "profile": prof, "zero_runs": zr, "trend_pairs": tp, "lifecycle": lc, **ft}


if __name__ == "__main__":
    run()
