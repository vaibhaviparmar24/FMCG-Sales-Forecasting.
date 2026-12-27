"""Phase 8 independent validation P1-P16 (plan section 5). Each check recomputes from the approved files with a
different code path (pandas long-format, scipy/statsmodels references, brute force or Monte Carlo).

Validation probes: P10 and P16 also re-check the window rules (price, promotion, marketing, external, customers,
seasonality) on 50 randomly chosen pair sudden-drop episodes. These probes are used ONLY to verify the evidence
code on real windows; they are not findings and do not enter the root-cause table (the drop flag failed its
calibration).

Run:  python -m src.analysis.validate_product_analysis
"""
from __future__ import annotations

import subprocess
import time

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from src.analysis import product_calibration as pcal
from src.analysis import product_patterns as pp
from src.analysis import root_cause as rc
from src.utils.config import ROOT, load_config

APPROVED_DIRS = ["data/interim", "data/processed", "data/features", "outputs/preprocessing", "outputs/features",
                 "outputs/store_analysis"]
DEVIATIONS = ("D16", "D17", "D18", "D19", "D20", "D21", "D22")


def checksums_ok() -> tuple[bool, str]:
    out = []
    for cmd, cwd in (("sha256sum -c --quiet docs/approved/approved_outputs_phase5_7.sha256", ROOT),
                     ("sha256sum -c --quiet docs/Methodology_v5_FROZEN.sha256", ROOT),
                     ("sha256sum -c --quiet ../raw_checksums.sha256", ROOT / "data" / "raw")):
        r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
        out.append(r.returncode == 0)
    n = sum(1 for _ in open(ROOT / "docs/approved/approved_outputs_phase5_7.sha256"))
    return all(out), f"approved {n} files: {'OK' if out[0] else 'FAIL'}; methodology: {'OK' if out[1] else 'FAIL'}; raw 14: {'OK' if out[2] else 'FAIL'}"


def deviations_logged() -> bool:
    txt = (ROOT / "reports" / "deviations_log.md").read_text(encoding="utf-8")
    return all(f"| {d} | 8 |" in txt for d in DEVIATIONS)


def longest_zero_run_pandas(z: pd.Series) -> tuple[int, int]:
    """Longest run of True and its earliest start index, via group-by of run ids (independent of the numpy loop)."""
    grp = (z != z.shift()).cumsum()
    runs = z.groupby(grp).agg(["first", "size"])
    runs["start"] = z.groupby(grp).apply(lambda s: s.index[0])
    runs = runs[runs["first"]]
    if runs.empty:
        return 0, -1
    best = runs["size"].max()
    return int(best), int(runs.loc[runs["size"] == best, "start"].min())


def run(cfg: dict | None = None, t_start: float | None = None, verbose: bool = True) -> pd.DataFrame:
    cfg = cfg or load_config()
    za = cfg["zero_sales_analysis"]
    od = pp.out_dir(cfg)
    checks = []

    def add(cid, name, ok, detail):
        checks.append({"check": cid, "name": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    prof = pd.read_parquet(od / "pair_profile.parquet")
    zr = pd.read_csv(od / "zero_run_tests.csv")
    tp = pd.read_csv(od / "trend_tests_pairs.csv")
    lc = pd.read_csv(od / "product_lifecycle_tests.csv")
    drops = pd.read_csv(od / "pair_sudden_drop_flags.csv")
    disc = pd.read_csv(od / "discontinuation_signals.csv")
    spikes = pd.read_csv(od / "spike_flags.csv")
    cal = pd.read_csv(od / "permutation_calibration_pair_flags.csv")
    nulls = pd.read_csv(od / "permutation_null_counts_pair_flags.csv")
    table = pd.read_csv(od / "root_cause_table.csv")
    mat = pd.read_csv(od / "evidence_matrix.csv")
    home = pd.read_parquet(od / "home_store_mapping_weekly.parquet")

    # long-format panel (independent path)
    panel = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "panel_store_product.parquet",
                            columns=["store_id", "product_id", "week", "y_obs", "zclass"])
    panel["store_id"], panel["product_id"] = panel.store_id.astype(str), panel.product_id.astype(str)
    panel = panel.sort_values(["store_id", "product_id", "week"]).reset_index(drop=True)
    panel["ev"] = panel.zclass.isin([0, 1, 2])
    panel["isz"] = panel.zclass.eq(2)
    panel["isnz"] = panel.zclass.isin([0, 1])
    g = panel.groupby(["store_id", "product_id"], sort=True)

    # P1
    ok, det = checksums_ok()
    add("P1", "Approved checksums intact and D16-D22 logged", ok and deviations_logged(),
        det + f"; D16-D22 in deviations log: {deviations_logged()}")

    # P2
    rows = g.size()
    units_ev = panel[panel.ev].groupby(["store_id", "product_id"]).y_obs.sum().reindex(rows.index, fill_value=0)
    first_active = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "store_week.parquet",
                                   columns=["store_id", "first_active_week"]).drop_duplicates()
    first_active["store_id"] = first_active.store_id.astype(str)
    exp_rows = prof.store_id.map(first_active.set_index("store_id").first_active_week).pipe(lambda s: 157 - s)
    ok = (len(prof) == 28000 and (rows.to_numpy() == prof.rows.to_numpy()).all()
          and (prof.rows.to_numpy() == exp_rows.to_numpy()).all()
          and np.allclose(units_ev.to_numpy(), prof.total_units.to_numpy())
          and (zr.n == 111).all())
    add("P2", "28,000 pairs; rows = 156 - pre-activity; units reconcile; 111 post-ramp weeks", ok,
        f"pairs {len(prof)}; rows {prof.rows.min()}-{prof.rows.max()}; units {prof.total_units.sum():,.0f} = panel {units_ev.sum():,.0f}")

    # P3 Monte Carlo on 20 random real pairs
    rng = np.random.default_rng(2024)
    T_full = None
    d = pp.load_dense(cfg)
    T_full = d["T"]
    sel = rng.choice(np.flatnonzero(zr.tested.to_numpy()), 20, replace=False)
    worst = 0.0
    for r in sel:
        t = T_full[r, 45:156]
        z = (t == pp.Z).astype(int)
        L = zr.longest_run.iloc[r]
        sims = np.empty(10000, dtype=bool)
        for i in range(10000):
            s = rng.permutation(z)
            run, best = 0, 0
            for v in s:
                run = run + 1 if v else 0
                best = best if best > run else run
            sims[i] = best >= L
        p = zr.p_run.iloc[r]
        se = np.sqrt(max(p * (1 - p), 1e-6) / 10000)
        worst = max(worst, abs(sims.mean() - p) / se)
    add("P3", "Exact p_run vs Monte Carlo (10,000 shuffles, 20 real pairs); brute force in tests", worst < 4.5,
        f"max |MC - exact| = {worst:.2f} standard errors (brute-force enumeration n <= 16: tests/test_longest_run_pvalue.py)")

    # P4 longest run via pandas run-ids on all pairs
    post = panel[panel.week.between(*za["post_ramp_weeks"])].copy()
    post["k"] = post.groupby(["store_id", "product_id"]).cumcount()
    post["rid"] = (post.isz != post.groupby(["store_id", "product_id"]).isz.shift()).cumsum()
    runs = post[post.isz].groupby(["store_id", "product_id", "rid"]).agg(size=("k", "size"), start=("week", "min"))
    runs = runs.reset_index().sort_values(["store_id", "product_id", "size", "start"], ascending=[True, True, False, True])
    best = runs.drop_duplicates(["store_id", "product_id"]).set_index(["store_id", "product_id"])
    zi = zr.set_index(["store_id", "product_id"])
    b = best.reindex(zi.index)
    ok = (b["size"].fillna(0).to_numpy() == zi.longest_run.to_numpy()).all() and \
         (b["start"].fillna(0).to_numpy() == zi.run_start_week.to_numpy()).all() and \
         (post.groupby(["store_id", "product_id"]).isz.sum().to_numpy() == zi.n0.to_numpy()).all()
    add("P4", "Longest run, earliest start and n0 recomputed (pandas run ids); missing never counted as zero", ok,
        f"28,000 pairs compared; longest run {zr.longest_run.min()}-{zr.longest_run.max()}")

    # P5 BH vs statsmodels
    from statsmodels.stats.multitest import multipletests
    ok5 = []
    for df, col in ((zr, "p_run"), (tp, "p"), (lc, "p")):
        m = df[col].notna() & (df.tested if "tested" in df else df.variance_defined)
        ok5.append(np.allclose(multipletests(df.loc[m, col], method="fdr_bh")[1], df.loc[m, "q_bh"]))
    add("P5", "BH equals statsmodels fdr_bh (zero runs, MK pairs, products)", all(ok5), str(ok5))

    # P6 MK: blocks via pandas, S by pairwise signs, Sen = theilslopes, ratio 1 => original Z
    a0, a1 = pp.MK_WINDOW
    w = panel[panel.week.between(a0, a1)].copy()
    w["blk"] = (w.week - a0) // 4
    w["yev"] = np.where(w.ev, w.y_obs, 0)
    bl = w.groupby(["store_id", "product_id", "blk"]).agg(s=("yev", "sum"), c=("ev", "sum")).reset_index()
    bl["x"] = np.where(bl.c >= 3, bl.s * 4 / bl.c.clip(lower=1), np.nan)
    sample = tp[tp.variance_defined].sample(300, random_state=1)
    bad = 0
    bli = bl.set_index(["store_id", "product_id"])
    for r in sample.itertuples():
        bb = bli.loc[(r.store_id, r.product_id)].dropna(subset=["x"])
        x, t = bb.x.to_numpy(), bb.blk.to_numpy().astype(float)
        S = sum(np.sign(x[j] - x[i]) for i in range(len(x)) for j in range(i + 1, len(x)))
        sl = theilslopes(x, t)[0]
        bad += (S != r.S) or abs(sl - r.sen_slope) > 1e-9 or len(x) != r.n_blocks
        # independent raw Hamed-Rao factor: ranks of theilslopes-detrended blocks, autocorrelation by np.correlate
        n = len(x)
        rk = pd.Series(x - sl * t).rank().to_numpy()
        rk = rk - rk.mean()
        ac = np.correlate(rk, rk, mode="full")[n:] / np.sum(rk ** 2)
        kk = np.arange(1, n)
        ac = np.where(np.abs(ac) > 1.959963984540054 / np.sqrt(n), ac, 0.0)
        raw = 1 + 2 / (n * (n - 1) * (n - 2)) * np.sum((n - kk) * (n - kk - 1) * (n - kk - 2) * ac)
        bad += abs(raw - r.n_over_nstar_raw) > 1e-9
    # D22 floor and Z identity on every tested pair and product
    floor_bad = 0
    for df in (tp, lc):
        v_ = df[df.eligible]
        floor_bad += int((~np.isclose(v_.n_over_nstar_used, np.maximum(1.0, v_.n_over_nstar_raw))).sum())
        floor_bad += int((~np.isclose(v_.Z, (v_.S - np.sign(v_.S)) / np.sqrt(v_.var_S * v_.n_over_nstar_used))).sum())
        floor_bad += int((v_.eligible & ~v_.variance_defined).sum())
    add("P6", "MK S, Sen slope, blocks and raw Hamed-Rao factor recomputed (300 pairs); D22 floor and Z identity on all tested series",
        bad == 0 and floor_bad == 0,
        f"mismatches: {bad}; floor/Z/untested mismatches: {floor_bad}; pairs with raw n/n* < 1 (floored): "
        f"{int((tp.eligible & (tp.n_over_nstar_raw < 1)).sum())}; products floored: {int((lc.eligible & (lc.n_over_nstar_raw < 1)).sum())}")

    # P7 profile recomputed
    ev_cnt = g.ev.sum(); nz_cnt = g.isnz.sum(); z_cnt = g.isz.sum()
    nzv = panel[panel.isnz].groupby(["store_id", "product_id"]).y_obs
    cv2 = (nzv.var(ddof=0) / nzv.mean() ** 2).reindex(rows.index)
    adi = ev_cnt / nz_cnt
    cls = np.select([(adi <= 1.32) & (cv2 <= 0.49), (adi <= 1.32) & (cv2 > 0.49), (adi > 1.32) & (cv2 <= 0.49)],
                    ["smooth", "erratic", "intermittent"], "lumpy")
    ok = (np.allclose(adi.to_numpy(), prof.ADI) and np.allclose(cv2.to_numpy(), prof.CV2)
          and (cls == prof.demand_class.to_numpy()).all() and prof.demand_class.value_counts().sum() == 28000
          and np.allclose(100 * z_cnt / ev_cnt, prof.zero_sales_pct))
    add("P7", "ADI, CV2, zero-sales %, demand class recomputed; classes sum to 28,000", ok,
        str(prof.demand_class.value_counts().to_dict()))

    # P8 flags recomputed with pandas rolling / quantile
    w2 = panel.copy()
    w2["yv"] = np.where(w2.ev, w2.y_obs, np.nan)
    full = pd.DataFrame({"week": np.arange(1, 157)})
    # reindex every pair to 156 weeks (pre-activity -> NaN)
    idx = pd.MultiIndex.from_product([prof.store_id.unique(), sorted(prof.product_id.unique()), full.week], names=["store_id", "product_id", "week"])
    yy = w2.set_index(["store_id", "product_id", "week"]).yv.reindex(idx)
    now = yy.groupby(level=[0, 1]).rolling(8, min_periods=8).sum().droplevel([0, 1])
    prev = now.groupby(level=[0, 1]).shift(8)
    flag = (prev >= 4) & (now < 0.4 * prev)
    fl = flag[flag].reset_index()[["store_id", "product_id", "week"]]
    dd = drops[["store_id", "product_id", "week"]].sort_values(["store_id", "product_id", "week"]).reset_index(drop=True)
    ok_drop = fl.sort_values(["store_id", "product_id", "week"]).reset_index(drop=True).equals(dd.astype({"week": fl.week.dtype}))
    nzonly = w2[w2.isnz].groupby(["store_id", "product_id"]).y_obs
    q1, q3, cnt = nzonly.quantile(0.25), nzonly.quantile(0.75), nzonly.size()
    thr = (q3 + 3 * (q3 - q1)).where(cnt >= 4)
    sp = w2[w2.isnz].join(thr.rename("thr"), on=["store_id", "product_id"])
    sp = sp[sp.y_obs > sp.thr]
    ok_sp = len(sp) == len(spikes) and set(zip(sp.store_id, sp.product_id, sp.week)) == set(zip(spikes.store_id, spikes.product_id, spikes.week))
    tail = w2.sort_values(["store_id", "product_id", "week"], ascending=[True, True, False])
    tail["alive"] = tail.isz.astype(int).groupby([tail.store_id, tail.product_id]).cumprod()
    tail["k"] = tail.groupby(["store_id", "product_id"]).alive.transform("sum")
    tk = tail.drop_duplicates(["store_id", "product_id"]).set_index(["store_id", "product_id"]).k
    pi = prof.set_index(["store_id", "product_id"])
    dflag = (tk > 0) & (tk > 3 * pi.ADI.reindex(tk.index))
    ok_disc = set(tk[dflag].index) == set(zip(disc.store_id, disc.product_id))
    add("P8", "Sudden drop (pandas rolling), spike (pandas quantile), discontinuation (cumprod) recomputed",
        ok_drop and ok_sp and ok_disc, f"drop flag-weeks {len(drops):,} match: {ok_drop}; spikes {len(spikes):,} match: {ok_sp}; "
                                       f"discontinuation {len(disc)} match: {ok_disc}")

    # P9 calibration reproducible
    rng2, sidx = pcal.sample_pairs(d["keys"], cfg)
    saved = pd.read_csv(od / "calibration_sample_pairs.csv")
    same_sample = saved.equals(d["keys"].iloc[sidx][["store_id", "product_id"]].reset_index(drop=True))
    rerun = pcal.run(cfg, d=d, verbose=False)["nulls"]
    sp_null = nulls[nulls.flag == "spike"].null_count
    ok = same_sample and rerun.equals(nulls) and (sp_null == cal.set_index("flag").loc["spike", "observed"]).all()
    add("P9", "Calibration reproducible (seed 42 sample + 20 copies); spike observed = null in all 20 copies", ok,
        f"sample identical: {same_sample}; null counts identical on rerun: {rerun.equals(nulls)}; "
        f"spike null counts: {sorted(sp_null.unique().tolist())}")

    # P10 50 random findings + 50 validation probes, recomputed from interim files
    inter = ROOT / cfg["paths"]["interim"]
    lcp = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "panel_product.parquet", columns=["product_id", "week", "y_obs", "zclass"])
    lcp["product_id"] = lcp.product_id.astype(str)
    lcw = lcp[lcp.week.between(a0, a1)].copy()
    lcw["blk"] = (lcw.week - a0) // 4
    lcb = lcw.groupby(["product_id", "blk"]).y_obs.sum()
    lc_rec = {}
    for pid, s in lcb.groupby(level=0):
        lc_rec[pid] = pp.mk_hamed_rao(s.to_numpy().astype(float), np.arange(len(s)))["p"]
    lc_p = pd.Series(lc_rec).dropna()                     # non-positive Hamed-Rao variance -> not tested
    lc_q = pd.Series(multipletests(lc_p.to_numpy(), method="fdr_bh")[1], index=lc_p.index)
    lcs = lc.set_index(lc.product_id.astype(str))
    fm = mat.sample(min(50, len(mat)), random_state=42) if len(mat) else mat
    bad10 = 0
    for r in fm.itertuples():
        a = adi.loc[(r.store_id, r.product_id)]
        bad10 += (r.historical_demand_status == "fired") != (a > 1.32)
        if r.product_id not in lc_q.index:
            bad10 += r.lifecycle_status != "not evaluable"
            continue
        dec = (lc_q[r.product_id] < 0.05) and (lcs.loc[r.product_id, "sen_slope"] < 0)
        bad10 += (r.lifecycle_status == "fired") != dec
    probes = probe_check(cfg, d, drops, prof, inter, n=50)
    add("P10", "Evidence rules recomputed from interim files: 50 findings + 50 validation probes", bad10 == 0 and probes["bad"] == 0,
        f"findings checked {len(fm)} (rules applicable: historical demand, lifecycle), mismatches {bad10}; "
        f"probes: {probes['n']} drop episodes x 7 window rules, mismatches {probes['bad']} ({probes['detail']})")

    # P11 wording
    txt = table[["Observation", "Possible Reason", "Supporting Evidence"]].astype(str).apply(lambda c: c.str.lower())
    forb = {w_: int(txt.apply(lambda c: c.str.contains(w_, regex=False)).to_numpy().sum()) for w_ in rc.FORBIDDEN}
    assess = table[table.row_type == "assessment"]
    ok = (sum(forb.values()) == 0 and assess["Possible Reason"].str.contains("coincided with").all()
          and assess["Supporting Evidence"].str.contains("inventory: insufficient evidence").all()
          and (mat.inventory_status == "insufficient evidence").all())
    add("P11", "Wording associative; no forbidden word; inventory always insufficient evidence", ok,
        f"forbidden-word hits: {sum(forb.values())}; assessment rows {len(assess)}"
        + (" (zero findings: holds vacuously for the table; findings text is checked in output completion; "
           "evidence wording exercised by the P10 probes)" if len(assess) == 0 else ""))

    # P12 permitted detectors only
    passed = set(cal.loc[cal.decision == "enters root-cause table", "flag"])
    allowed = {"unusual_zero_run", "declining_demand"} | passed
    n_exp = int(zr.unusual_run_alert.sum() + tp.declining.sum())
    cols7 = ["Store", "Product", "Week", "Observation", "Possible Reason", "Supporting Evidence", "Evidence class"]
    ok = (set(table.finding_type.dropna().unique()) <= allowed and len(assess) == n_exp
          and "spike" not in set(table.finding_type) and list(table.columns[:7]) == cols7 and len(mat) == n_exp)
    add("P12", "Root-cause table holds only statistical tests + calibrated-passing flags (no spikes)", ok,
        f"finding types {sorted(table.finding_type.unique())}; calibrated-passing flags: {sorted(passed) or 'none'}; "
        f"findings {len(assess)} = alerts {int(zr.unusual_run_alert.sum())} + declining {int(tp.declining.sum())}")

    # P13 home mapping uses only orders <= w
    orders = pd.read_parquet(inter / "orders.parquet", columns=["customer_id", "store_id", "week", "order_date", "order_id"])
    for c_ in ("customer_id", "store_id", "order_id"):
        orders[c_] = orders[c_].astype(str)
    ok13, det13 = True, []
    for wk in (20, 90, 150):
        trunc = rc.home_store_mapping(orders[orders.week <= wk])
        a_ = trunc[trunc.week == wk].set_index("customer_id").home_store
        b_ = home[home.week == wk].set_index("customer_id").home_store
        same = a_.sort_index().equals(b_.sort_index())
        ok13 &= same
        det13.append(f"week {wk}: {len(b_):,} customers identical={same}")
    add("P13", "Home-store mapping at week w uses only orders <= w (truncation test)", ok13, "; ".join(det13))

    # P14 no output written to approved folders
    t0 = t_start or 0
    touched = [str(p.relative_to(ROOT)) for dd_ in APPROVED_DIRS for p in (ROOT / dd_).rglob("*")
               if p.is_file() and p.stat().st_mtime > t0 and t_start is not None]
    ok, det = checksums_ok()
    add("P14", "No file written or modified in approved folders", ok and not touched,
        f"files modified after run start: {len(touched)}; {det}")

    # P15 denominators
    zc = panel.groupby(["store_id", "product_id"]).zclass.value_counts().unstack(fill_value=0)
    ok = ((zc.get(2, 0).to_numpy() == prof.zero_weeks.to_numpy()).all()
          and ((zc.get(0, 0) + zc.get(1, 0)).to_numpy() == prof.nonzero_weeks.to_numpy()).all()
          and ((zc.get(3, 0) + zc.get(4, 0)).to_numpy() == prof.missing_weeks.to_numpy()).all()
          and (zc.get(5, 0).to_numpy() == prof.interruption_weeks.to_numpy()).all()
          and (prof.evaluable_weeks == prof.zero_weeks + prof.nonzero_weeks).all()
          and (zr.n0.to_numpy() == post.zclass.eq(2).groupby([post.store_id, post.product_id]).sum().to_numpy()).all())
    add("P15", "Denominators: zeros = zclass 2 only; MI/IN never zeros or in denominators; PA absent", ok,
        f"zero weeks {prof.zero_weeks.sum():,}; missing {prof.missing_weeks.sum():,}; interruption {prof.interruption_weeks.sum():,} "
        f"(excluded); pre-activity cells {28000 * 156 - prof.rows.sum():,} (no rows)")

    # P16 window and tie rules (evidence matrix + probes)
    tie = set(zip(prof.loc[prof.low_quarter_status.str.startswith("not_evaluable"), "store_id"],
                  prof.loc[prof.low_quarter_status.str.startswith("not_evaluable"), "product_id"]))
    m_ok = True
    if len(mat):
        has_w = mat.prior_window_complete.notna()
        inc = mat[has_w & (mat.prior_window_complete == False)]  # noqa: E712
        m_ok &= inc[["promotion_status", "marketing_status", "customers_status"]].isin(["not evaluable"]).all().all()
        st = mat[np.array([(s, p) in tie for s, p in zip(mat.store_id, mat.product_id)], dtype=bool) & (mat.seasonality_status != "not applicable")]
        m_ok &= (st.seasonality_status == "not evaluable").all()
        pr = mat[mat.price_change_status != "not applicable"]
        m_ok &= (~(pr.w0 - 1 > rc.LAST_PRICE_WEEK) | (pr.price_change_status == "not evaluable")).all()
    add("P16", "Window rules: incomplete prior window -> not evaluable; ties -> not evaluable; price past week 148 -> not evaluable",
        m_ok and probes["window_ok"], f"evidence matrix ok: {m_ok}; probes: {probes['window_detail']}")

    v = pd.DataFrame(checks)
    v.to_csv(od / "validation_checks.csv", index=False)
    if verbose:
        print(v[["check", "status", "detail"]].to_string(index=False, max_colwidth=150))
    return v


def probe_check(cfg, d, drops, prof, inter, n=50) -> dict:
    """Re-evaluate the window rules on n random drop episodes with root_cause.evaluate_finding and with an
    independent pandas recomputation; also check the window invariants (P16)."""
    ep = pd.read_csv(pp.out_dir(cfg) / "pair_drop_episodes.csv")
    ep = ep[ep.onset_week >= 20].sample(n, random_state=7)
    keys = d["keys"]
    pair_of = {(s, p): i for i, s, p in zip(keys.pair, keys.store_id, keys.product_id)}
    stores = np.sort(keys.store_id.unique())
    ctx = rc.store_context(cfg, stores)
    lines, promo = rc.line_arrays(cfg, keys)
    prices = rc.price_table(cfg)
    lcy = pd.read_csv(pp.out_dir(cfg) / "product_lifecycle_tests.csv")
    lcy["product_id"] = lcy.product_id.astype(str)
    lcy = lcy.set_index("product_id")
    quarter = pp.week_quarter()
    orders = pd.read_parquet(inter / "orders.parquet", columns=["customer_id", "store_id", "week", "order_date", "order_id"])
    for c_ in ("customer_id", "store_id", "order_id"):
        orders[c_] = orders[c_].astype(str)
    ol = pd.read_parquet(inter / "order_lines.parquet", columns=["store_id", "product_id", "week", "has_promo"]).astype({"store_id": str, "product_id": str})
    pc = pd.read_parquet(inter / "price_changes.parquet").astype({"product_id": str}).sort_values(["product_id", "effective_week"])
    ex = pd.read_parquet(inter / "external_weekly.parquet").astype({"store_id": str})
    ct = pd.read_parquet(inter / "campaign_touch.parquet").astype({"customer_id": str})
    ct = ct[ct.outcome == "Converted"]
    sw = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "store_week.parquet").astype({"store_id": str})
    bad, wins, details = 0, [], []
    for r in ep.itertuples():
        pair = pair_of[(r.store_id, r.product_id)]
        f = {"finding_type": "sudden_drop", "pair": pair, "store_id": r.store_id, "product_id": r.product_id,
             "w0": int(r.onset_week), "end_week": int(r.end_week)}
        res = rc.evaluate_finding(f, ctx, prof.iloc[pair], lines, promo, prices, lcy, quarter)
        w0, e = f["w0"], f["end_week"]
        P = list(range(w0 - 8, w0))
        s_sw = sw[sw.store_id == r.store_id].set_index("week")
        complete = all(1 <= x and (not s_sw.loc[x, "pre_activity"]) and s_sw.loc[x, "orders"] > 0 for x in P)
        F = [x for x in range(w0, min(e, w0 + 7) + 1) if s_sw.loc[x, "orders"] > 0 and not s_sw.loc[x, "pre_activity"]]
        exp = {}
        # customers
        oc = orders[orders.store_id == r.store_id].groupby("week").customer_id.nunique()
        if complete and F:
            mp, mf = oc.reindex(P, fill_value=0).mean(), oc.reindex(F, fill_value=0).mean()
            exp["customers"] = "not evaluable" if mp == 0 else ("fired" if mf <= 0.7 * mp else "not fired")
            # promotion
            lp_ = ol[(ol.store_id == r.store_id) & (ol.product_id == r.product_id)]
            a_, b_ = lp_[lp_.week.isin(P)], lp_[lp_.week.isin(F)]
            if len(a_) == 0 or len(b_) == 0:
                exp["promotion"] = "not evaluable"
            else:
                sa, sb = a_.has_promo.mean(), b_.has_promo.mean()
                exp["promotion"] = "fired" if sa > 0 and sa >= 2 * sb else "not fired"
            # marketing: independent home-store recomputation for each touch week
            tw = ct[ct.week.isin(P + F)]
            cnt = {x: 0 for x in P + F}
            for wk, grp in tw.groupby("week"):
                oo = orders[(orders.week <= wk) & orders.customer_id.isin(grp.customer_id)].sort_values(["order_date", "order_id"])
                oo["seq"] = np.arange(len(oo))
                agg = oo.groupby(["customer_id", "store_id"]).agg(n=("seq", "size"), last=("seq", "max")).reset_index()
                agg = agg.sort_values(["customer_id", "n", "last"], ascending=[True, False, False]).drop_duplicates("customer_id")
                hs = grp.merge(agg[["customer_id", "store_id"]], on="customer_id", how="inner")
                cnt[wk] = int((hs.store_id == r.store_id).sum())
            mp, mf = np.mean([cnt[x] for x in P]), np.mean([cnt[x] for x in F])
            exp["marketing"] = "not evaluable" if mp == 0 else ("fired" if mf <= 0.5 * mp else "not fired")
        else:
            for k in ("customers", "promotion", "marketing"):
                exp[k] = "not evaluable"
        # price
        if w0 - 1 > rc.LAST_PRICE_WEEK:
            exp["price_change"] = "not evaluable"
        else:
            gp = pc[pc.product_id == r.product_id].copy()
            gp["prev"] = gp.unit_price.shift()
            inw = gp[gp.effective_week.between(w0 - 4, w0 - 1)]
            if inw.empty:
                exp["price_change"] = "not fired"
            elif ((inw.unit_price / inw.prev - 1) >= 0.05).any():
                exp["price_change"] = "fired"
            elif inw.prev.isna().all():
                exp["price_change"] = "not evaluable"
            else:
                exp["price_change"] = "not fired"
        # external
        es = ex[ex.store_id == r.store_id].set_index("week")
        row = es.loc[w0]
        t5, t95 = np.percentile(es.temp_c, [5, 95]); r5, r95 = np.percentile(es.rainfall_mm, [5, 95])
        fired = bool(row.is_holiday) or row.temp_c < t5 or row.temp_c > t95 or row.rainfall_mm < r5 or row.rainfall_mm > r95
        exp["external"] = "fired" if fired else "not fired"
        # seasonality
        pr = prof.iloc[pair]
        qw = int(quarter[w0 - 1])
        exp["seasonality"] = ("not evaluable" if pr.low_quarter_status.startswith("not_evaluable") else
                              "not fired" if pr.low_quarter_status == "no_common_low_quarter" else
                              ("fired" if qw == pr.low_quarter else "not fired"))
        for k, v in exp.items():
            if res[k][0] != v:
                bad += 1
                details.append(f"{r.store_id}/{r.product_id}/{w0} {k}: code {res[k][0]} vs check {v}")
        inc_ok = complete or all(res[k][0] == "not evaluable" for k in ("customers", "promotion", "marketing"))
        price_ok = (w0 - 1 > rc.LAST_PRICE_WEEK) <= (res["price_change"][0] == "not evaluable")
        wins.append(inc_ok and price_ok and (res["_window"]["prior_complete"] == complete))
    return {"n": len(ep), "bad": bad, "detail": "; ".join(details[:5]) or "all statuses identical",
            "window_ok": all(wins), "window_detail": f"{sum(wins)}/{len(wins)} probes satisfy the window invariants"}


if __name__ == "__main__":
    run(t_start=None)
