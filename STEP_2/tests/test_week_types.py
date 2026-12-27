"""Week types and windows (D16, D20): missing (MI) and interruption (IN) weeks are never zeros; pre-activity (PA)
is excluded; MI/IN break runs; windows containing MI/IN/PA are incomplete; tie and data-availability rules."""
import numpy as np
import pandas as pd

from src.analysis import product_patterns as pp
from src.analysis import root_cause as rc
from src.utils.config import load_config

CFG = load_config()
N = pp.N_WEEKS


def make(rows):
    """rows: list of (T, Y) arrays of length 156."""
    T = np.array([r[0] for r in rows], dtype=np.int8)
    Y = np.array([r[1] for r in rows], dtype=float)
    keys = pd.DataFrame({"store_id": [f"S{i}" for i in range(len(rows))], "product_id": "P1", "category_id": "C1"})
    keys["pair"] = np.arange(len(rows))
    return {"keys": keys, "T": T, "Y": Y, "LB": np.zeros(T.shape, bool), "K": np.zeros(T.shape, int)}


def series(nz_every=3):
    T = np.full(N, pp.Z, dtype=np.int8)
    T[::nz_every] = pp.NZ
    Y = np.where(T == pp.NZ, 2.0, 0.0)
    return T, Y


def test_profile_denominators_exclude_missing_interruption_preactivity():
    T, Y = series()
    T2, Y2 = T.copy(), Y.copy()
    T2[0:2] = pp.PA; Y2[0:2] = np.nan           # pre-activity
    T2[4] = pp.IN; Y2[4] = 0                    # interruption (stored as 0)
    T2[10] = pp.MI; Y2[10] = np.nan             # missing
    T2[11] = pp.MI; Y2[11] = np.nan
    d = make([(T, Y), (T2, Y2)])
    prof = pp.pair_profile(d)
    b = prof.iloc[1]
    z = int(((T2 == pp.Z)).sum()); nz = int((T2 == pp.NZ).sum())
    assert b.zero_weeks == z and b.nonzero_weeks == nz
    assert b.evaluable_weeks == z + nz
    assert b.missing_weeks == 2 and b.interruption_weeks == 1 and b.rows == N - 2
    assert abs(b.zero_sales_pct - 100 * z / (z + nz)) < 1e-12
    assert abs(b.ADI - (z + nz) / nz) < 1e-12
    assert abs(b.ADI_sens_incl_interruption - (z + nz + 1) / nz) < 1e-12
    assert abs(b.mean_units_evaluable - Y2[(T2 == pp.Z) | (T2 == pp.NZ)].mean()) < 1e-12


def test_missing_and_interruption_break_zero_runs():
    T = np.full(N, pp.NZ, dtype=np.int8); Y = np.ones(N)
    T[60:70] = pp.Z; Y[60:70] = 0               # weeks 61-70 zero (10)
    T[64] = pp.MI; Y[64] = np.nan               # breaks into 4 + 5
    d = make([(T, Y)])
    zr = pp.zero_run_tests(d, CFG).iloc[0]
    assert zr.longest_run == 5 and zr.n0 == 9 and zr.n_missing == 1 and zr.n == 111
    assert zr.run_start_week == 66 and zr.run_end_week == 70


def test_discontinuation_stops_at_missing():
    T, Y = series(2)
    T[-6:] = pp.Z; Y[-6:] = 0
    T[-4] = pp.MI; Y[-4] = np.nan
    k, _ = pp.discontinuation(T[None], pp.adi_from_types(T[None]))
    assert k[0] == 3


def test_drop_window_incomplete_with_missing():
    T = np.full(N, pp.NZ, dtype=np.int8); Y = np.full(N, 3.0)
    T[100:108] = pp.Z; Y[100:108] = 0           # drop at weeks 101-108
    d1 = pp.drop_flags(T[None], Y[None], CFG)["flag"][0]
    assert d1[107]                              # week 108: S_now 0 < 0.4 * 24
    T2, Y2 = T.copy(), Y.copy(); T2[95] = pp.MI; Y2[95] = np.nan
    d2 = pp.drop_flags(T2[None], Y2[None], CFG)["flag"][0]
    assert not d2[95:111].any()                 # every window containing week 96 is incomplete


def test_mk_blocks_scale_and_missing():
    T = np.full(N, pp.NZ, dtype=np.int8); Y = np.full(N, 2.0)
    T[48] = pp.MI; Y[48] = np.nan                         # block 1: 3 of 4 evaluable -> scaled 6 * 4/3 = 8
    T[52:54] = pp.MI; Y[52:54] = np.nan                   # block 2: 2 of 4 -> missing
    tot, _, _ = pp.block_totals(T[None], Y[None], CFG)
    assert tot[0, 0] == 8 and np.isnan(tot[0, 1]) and tot[0, 2] == 8


def test_seasonality_ties_not_evaluable():
    T = np.full(N, pp.Z, dtype=np.int8); Y = np.zeros(N)
    q = pp.week_quarter()
    for yr, (a, b) in pp.YEARS.items():
        for qq in (2, 3):                                  # Q1 and Q4 both zero -> tie for lowest
            w = [c for c in range(a - 1, b) if q[c] == qq][0]
            T[w] = pp.NZ; Y[w] = 5
    prof = pp.quarter_profile(T[None], Y[None]).iloc[0]
    assert prof.low_quarter_status == "not_evaluable_tie"
    assert prof.peak_status == "not_evaluable_tie" and prof.seasonal_demand == "not evaluable"


def _ctx(active):
    S = active.shape[0]
    return {"spos": {"S0": 0}, "active": active, "customers": np.full((S, N), 10.0), "touches": np.full((S, N), 2.0),
            "holiday": np.zeros((S, N)), "temp": np.full((S, N), 20.0), "rain": np.full((S, N), 1.0),
            "pct": {"temp": (np.array([10.0]), np.array([30.0])), "rain": (np.array([0.0]), np.array([5.0]))}}


def test_incomplete_prior_window_not_evaluable_and_price_after_148():
    active = np.ones((1, N), bool)
    active[0, 95] = False                                  # week 96 no orders
    ctx = _ctx(active)
    prof = pd.Series({"ADI": 3.0, "low_quarter_status": "not_evaluable_tie", "low_quarter": 0})
    lines = np.ones((1, N), int); promo = np.zeros((1, N), int)
    lc = pd.DataFrame({"variance_defined": [True], "declining": [False], "q_bh": [0.5], "sen_slope": [0.1]}, index=["P1"])
    prices = {"P1": pd.DataFrame({"effective_week": [99], "unit_price": [110.0], "prev_price": [100.0], "pct_change": [0.10]})}
    f = {"finding_type": "sudden_drop", "pair": 0, "store_id": "S0", "product_id": "P1", "w0": 100, "end_week": 104}
    res = rc.evaluate_finding(f, ctx, prof, lines, promo, prices, lc, pp.week_quarter())
    for rule in ("promotion", "marketing", "customers"):
        assert res[rule][0] == "not evaluable"            # prior window 92-99 contains week 96
    assert res["seasonality"][0] == "not evaluable"
    assert res["price_change"][0] == "fired"              # +10% in week 99 within [96, 99]
    assert res["inventory"][0] == "insufficient evidence"
    f2 = dict(f, w0=151, end_week=156)
    res2 = rc.evaluate_finding(f2, _ctx(np.ones((1, N), bool)), prof, lines, promo, prices, lc, pp.week_quarter())
    assert res2["price_change"][0] == "not evaluable"     # window 147-150 passes week 148
    assert res2["customers"][0] == "not fired"
    assert res2["promotion"][0] == "not fired"            # lines in both windows, promo share 0 in both: no fall


def test_promotion_requires_lines_in_both_windows():
    ctx = _ctx(np.ones((1, N), bool))
    prof = pd.Series({"ADI": 3.0, "low_quarter_status": "evaluable", "low_quarter": 1})
    lc = pd.DataFrame({"variance_defined": [False], "declining": [False], "q_bh": [np.nan], "sen_slope": [np.nan]}, index=["P1"])
    lines = np.zeros((1, N), int); promo = np.zeros((1, N), int)
    lines[0, 90:98] = 2; promo[0, 90:98] = 2              # prior weeks 91-98 all promo; no lines from week 99
    f = {"finding_type": "unusual_zero_run", "pair": 0, "store_id": "S0", "product_id": "P1", "w0": 99, "end_week": 110}
    res = rc.evaluate_finding(f, ctx, prof, lines, promo, {}, lc, pp.week_quarter())
    assert res["promotion"][0] == "not evaluable"
    assert res["lifecycle"][0] == "not evaluable"
    lines[0, 98:100] = 1                                    # one line in each of weeks 99-100, no promo
    res = rc.evaluate_finding(f, ctx, prof, lines, promo, {}, lc, pp.week_quarter())
    assert res["promotion"][0] == "fired"                   # share 1.0 >= 2 x 0.0
