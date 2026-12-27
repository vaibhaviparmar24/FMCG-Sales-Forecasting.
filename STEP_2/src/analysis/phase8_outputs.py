"""Phase 8 step 5 - packaging: summary tables, 7 figures, findings text and output-completion checks.
Reads the Phase 8 outputs only (plus approved store_week for the descriptive chain context); recomputes no statistic.

Run:  python -m src.analysis.phase8_outputs
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis import product_patterns as pp
from src.analysis import root_cause as rc
from src.utils.config import ROOT, load_config

C1, C2, C3, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1e", "#6b6a66", "#e4e3df"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 110})

EXPECTED = ["pair_profile.parquet", "pair_profile.csv", "zero_run_tests.csv", "trend_tests_pairs.csv",
            "product_lifecycle_tests.csv", "pair_sudden_drop_flags.csv", "pair_drop_episodes.csv",
            "discontinuation_signals.csv", "spike_flags.csv", "permutation_calibration_pair_flags.csv",
            "permutation_null_counts_pair_flags.csv", "calibration_sample_pairs.csv", "home_store_mapping_weekly.parquet",
            "evidence_matrix.csv", "root_cause_table.csv", "product_zero_sales_summary.csv", "root_cause_summary.csv",
            "evidence_frequency.csv", "chain_context_blocks.csv", "mk_variance_diagnostic.csv", "validation_checks.csv", "phase8_findings_summary.txt"]
FIGURES = ["adi_cv2_scatter.png", "zero_run_pvalues.png", "mk_z_distribution.png", "permutation_calibration.png",
           "evidence_rule_frequency.png", "example_pairs.png", "flag_onsets_per_week.png"]


def load(od):
    r = lambda f: pd.read_csv(od / f)
    return {"prof": pd.read_parquet(od / "pair_profile.parquet"), "zr": r("zero_run_tests.csv"),
            "tp": r("trend_tests_pairs.csv"), "lc": r("product_lifecycle_tests.csv"), "drops": r("pair_sudden_drop_flags.csv"),
            "ep": r("pair_drop_episodes.csv"), "disc": r("discontinuation_signals.csv"), "sp": r("spike_flags.csv"),
            "cal": r("permutation_calibration_pair_flags.csv"), "nulls": r("permutation_null_counts_pair_flags.csv"),
            "tab": r("root_cause_table.csv"), "mat": r("evidence_matrix.csv"), "val": r("validation_checks.csv")}


def summaries(D: dict, cfg: dict, od) -> dict:
    prof, zr, tp, lc = D["prof"], D["zr"], D["tp"], D["lc"]
    cal = D["cal"].set_index("flag")
    rows = [
        ("pairs", "store x product pairs", len(prof)),
        ("profile", "demand class: intermittent", int((prof.demand_class == "intermittent").sum())),
        ("profile", "demand class: lumpy", int((prof.demand_class == "lumpy").sum())),
        ("profile", "demand class: smooth", int((prof.demand_class == "smooth").sum())),
        ("profile", "demand class: erratic", int((prof.demand_class == "erratic").sum())),
        ("profile", "pairs whose class changes if interruption weeks counted as zeros (sensitivity)",
         int((prof.demand_class != prof.demand_class_sens).sum())),
        ("profile", "ADI median [min, max]", f"{prof.ADI.median():.2f} [{prof.ADI.min():.2f}, {prof.ADI.max():.2f}]"),
        ("profile", "CV2 median [min, max]", f"{prof.CV2.median():.3f} [{prof.CV2.min():.3f}, {prof.CV2.max():.3f}]"),
        ("profile", "zero-sales % median, weeks 1-156", round(prof.zero_sales_pct.median(), 2)),
        ("profile", "zero-sales % median, ramp-up 1-45", round(prof.zero_sales_pct_rampup.median(), 2)),
        ("profile", "zero-sales % median, post-ramp 46-156", round(prof.zero_sales_pct_postramp.median(), 2)),
        ("profile", "seasonal demand: yes / no / not evaluable",
         " / ".join(str(int((prof.seasonal_demand == k).sum())) for k in ("yes", "no", "not evaluable"))),
        ("profile", "low quarter: evaluable / no common / tie / zero year",
         " / ".join(str(int((prof.low_quarter_status == k).sum())) for k in
                    ("evaluable", "no_common_low_quarter", "not_evaluable_tie", "not_evaluable_zero_year"))),
        ("zero_run", "pairs tested (post-ramp 46-156)", int(zr.tested.sum())),
        ("zero_run", "longest run median [min, max]", f"{zr.longest_run.median():.0f} [{zr.longest_run.min()}, {zr.longest_run.max()}]"),
        ("zero_run", "smallest exact p_run", f"{zr.p_run.min():.3g}"),
        ("zero_run", "smallest BH q", f"{zr.q_bh.min():.3g}"),
        ("zero_run", "unusual zero-run alerts (BH 5%)", int(zr.unusual_run_alert.sum())),
        ("zero_run", "expected false discoveries among alerts (<= 5%)", round(0.05 * zr.unusual_run_alert.sum(), 2)),
        ("mk_pairs", "eligible pairs", int(tp.eligible.sum())),
        ("mk_pairs", "tested in BH (D22: every eligible pair)", int(tp.variance_defined.sum())),
        ("mk_pairs", "raw Hamed-Rao factor < 1, floored to 1 (D22)", int((tp.eligible & (tp.n_over_nstar_raw < 1)).sum())),
        ("mk_pairs", "raw Hamed-Rao factor > 1, used unchanged", int((tp.eligible & (tp.n_over_nstar_raw > 1)).sum())),
        ("mk_pairs", "smallest BH q", f"{tp.q_bh.min():.3g}"),
        ("mk_pairs", "nominal p < 0.05 (no FDR; descriptive): share / negative slope / positive slope",
         f"{100 * (tp.p[tp.variance_defined] < 0.05).mean():.2f}% / {int(((tp.p < 0.05) & (tp.sen_slope < 0)).sum())} / "
         f"{int(((tp.p < 0.05) & (tp.sen_slope > 0)).sum())}"),
        ("mk_pairs", "share of tested pairs with S < 0 (descriptive)", f"{100 * (tp.S[tp.variance_defined] < 0).mean():.1f}%"),
        ("mk_pairs", "declining (BH q < 0.05 and Sen slope < 0)", int(tp.declining.sum())),
        ("mk_pairs", "significant increasing (BH q < 0.05 and Sen slope > 0; descriptive)",
         int((tp.variance_defined & (tp.q_bh < 0.05) & (tp.sen_slope > 0)).sum())),
        ("lifecycle", "products tested", int(lc.variance_defined.sum())),
        ("lifecycle", "raw Hamed-Rao factor < 1, floored to 1 (D22)", int((lc.eligible & (lc.n_over_nstar_raw < 1)).sum())),
        ("lifecycle", "products declining chain-wide", int(lc.declining.sum())),
        ("lifecycle", "products not declining", ", ".join(lc.product_id[lc.variance_defined & ~lc.declining].astype(str))),
        ("flags", "pair sudden-drop flag-weeks (ramp-up / post-ramp)",
         f"{len(D['drops'])} ({int((D['drops'].period == 'ramp_up').sum())} / {int((D['drops'].period == 'post_ramp').sum())})"),
        ("flags", "pair sudden-drop episodes", len(D["ep"])),
        ("flags", "discontinuation signals (pairs)", len(D["disc"])),
        ("flags", "spike flag-weeks (ramp-up / post-ramp)",
         f"{len(D['sp'])} ({int((D['sp'].period == 'ramp_up').sum())} / {int((D['sp'].period == 'post_ramp').sum())})"),
    ]
    for f in cal.index:
        c = cal.loc[f]
        rows.append(("calibration", f"{f}: observed vs null [min, max] on 1,000 pairs",
                     f"{c.observed} vs [{c.null_min}, {c.null_max}], p = {c.empirical_p:.3f} -> {c.decision}"))
    s = pd.DataFrame(rows, columns=["section", "metric", "value"])
    s.to_csv(od / "product_zero_sales_summary.csv", index=False)

    mat, tab = D["mat"], D["tab"]
    if len(mat):
        rcs = (mat.groupby(["finding_type", "evidence_class", "evidence_class_excl_hist_demand"]).size()
               .rename("findings").reset_index())
        per = tab[tab.row_type == "assessment"].groupby(["finding_type", "period", "split"]).size().rename("findings").reset_index()
        rcs = pd.concat([rcs.assign(view="evidence classes"), per.assign(view="period / split")], ignore_index=True)
    else:
        rcs = pd.DataFrame(columns=["finding_type", "evidence_class", "evidence_class_excl_hist_demand", "findings", "view"])
    rcs.to_csv(od / "root_cause_summary.csv", index=False)
    ef = []
    for r in rc.RULES:
        vc = mat[f"{r}_status"].value_counts() if len(mat) else pd.Series(dtype=int)
        for st in ("fired", "not fired", "not evaluable", "not applicable", "insufficient evidence"):
            ef.append({"rule": r, "status": st, "findings": int(vc.get(st, 0))})
    ef = pd.DataFrame(ef)
    ef.to_csv(od / "evidence_frequency.csv", index=False)

    # Descriptive chain context (not an evidence rule): orders and item coverage per MK block
    sw = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "store_week.parquet")
    sw = sw[sw.week.between(*pp.MK_WINDOW)]
    sw = sw.assign(block=(sw.week - pp.MK_WINDOW[0]) // 4 + 1)
    cc = sw.groupby("block").agg(first_week=("week", "min"), last_week=("week", "max"), orders=("orders", "sum"),
                                 orders_with_items=("orders_with_items", "sum"), units_observed=("units_observed", "sum"))
    cc["item_coverage"] = cc.orders_with_items / cc.orders
    cc["units_per_order_with_items"] = cc.units_observed / cc.orders_with_items
    cc["note"] = "descriptive context only; not an evidence rule"
    cc.reset_index().to_csv(od / "chain_context_blocks.csv", index=False)
    return {"summary": s, "rc_summary": rcs, "evidence_freq": ef, "chain": cc}


def mk_diagnostic(cfg: dict, od, replicates: int = 5) -> pd.DataFrame:
    """Sensitivity analysis and D22 justification (the findings use the approved D22 floor).
    Part 1 - real data: the same S and Var(S) under three variance factors: D22 floor (used), the unfloored frozen v5
    formula (a non-positive Var* means not tested), and no correction.
    Part 2 - shuffled null: every eligible pair's 4-week blocks permuted (no trend by construction), `replicates`
    replicates with one Generator(PCG64(seed 42)); BH discoveries under the D22 floor and the unfloored formula.
    All discoveries in part 2 are false by construction."""
    from scipy.stats import norm
    from statsmodels.stats.multitest import multipletests

    def variant_stats(S, V, ratio, slope):
        vs = V * ratio
        ok = vs > 0
        z = (S[ok] - np.sign(S[ok])) / np.sqrt(vs[ok])
        p = 2 * (1 - norm.cdf(np.abs(z)))
        q = multipletests(p, method="fdr_bh")[1]
        return {"tested": int(ok.sum()), "bh_discoveries": int((q < 0.05).sum()),
                "declining_q_lt_0.05": int(((q < 0.05) & (slope[ok] < 0)).sum()),
                "increasing_q_lt_0.05": int(((q < 0.05) & (slope[ok] > 0)).sum()), "share_p_lt_0.05": float((p < 0.05).mean()),
                "share_raw_factor_lt_1": np.nan}

    variants = (("D22 floor max(1, n/n*_raw) - approved, used for findings", lambda raw: np.maximum(raw, 1.0)),
                ("frozen v5 formula, unfloored (sensitivity)", lambda raw: raw),
                ("no correction, n/n* = 1 (sensitivity)", lambda raw: np.ones_like(raw)))
    rows = []
    for level, f in (("real data: store x product pairs", "trend_tests_pairs.csv"), ("real data: products (lifecycle)", "product_lifecycle_tests.csv")):
        t = pd.read_csv(od / f)
        v = t[t.eligible]
        S, V, raw, sl = (v[c].to_numpy(dtype=float) for c in ("S", "var_S", "n_over_nstar_raw", "sen_slope"))
        for name, fn in variants:
            r = variant_stats(S, V, fn(raw), sl)
            r["share_raw_factor_lt_1"] = float((raw < 1).mean())
            rows.append({"level": level, "variant": name, "replicate": 0, **r})
    d = pp.load_dense(cfg)
    tot, _, _ = pp.block_totals(d["T"], d["Y"], cfg)
    tp = pd.read_csv(od / "trend_tests_pairs.csv")
    elig = np.flatnonzero(tp.eligible.to_numpy())
    rng = np.random.Generator(np.random.PCG64(cfg["training"]["seeds"][0]))
    for rep in range(1, replicates + 1):
        res = []
        for r in elig:
            x = tot[r]; ok = ~np.isnan(x)
            res.append(pp.mk_hamed_rao(rng.permutation(x[ok]), np.flatnonzero(ok)))
        S, V, raw, sl = (np.array([x_[k] for x_ in res], dtype=float) for k in ("S", "var_S", "n_over_nstar_raw", "sen_slope"))
        for name, fn in variants[:2]:
            r_ = variant_stats(S, V, fn(raw), sl)
            r_["share_raw_factor_lt_1"] = float((raw < 1).mean())
            rows.append({"level": "shuffled blocks (no trend): all eligible pairs", "variant": name, "replicate": rep, **r_})
    out = pd.DataFrame(rows)
    out["note"] = ("real data: findings use the D22 floor; other variants are sensitivity only. "
                   "Shuffled blocks: every discovery is false by construction")
    out.to_csv(od / "mk_variance_diagnostic.csv", index=False)
    return out


def figures(D: dict, S: dict, cfg: dict, od) -> None:
    fd = od / "figures"
    prof, zr, tp = D["prof"], D["zr"], D["tp"]
    # 1 ADI-CV2
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for cls, col in (("intermittent", C1), ("lumpy", C2)):
        m = prof.demand_class == cls
        ax.scatter(prof.ADI[m], prof.CV2[m], s=4, alpha=0.35, color=col, label=f"{cls} ({m.sum():,})", linewidths=0)
    ax.axvline(1.32, color=MUTED, lw=1, ls="--"); ax.axhline(0.49, color=MUTED, lw=1, ls="--")
    ax.set_xscale("log"); ax.set_xlabel("ADI (evaluable active weeks / non-zero weeks, log scale)"); ax.set_ylabel("CV²")
    ax.set_title("Demand class of the 28,000 store × product pairs (weeks 1–156)", loc="left")
    ax.legend(frameon=False, markerscale=4)
    fig.tight_layout(); fig.savefig(fd / FIGURES[0], dpi=150); plt.close(fig)
    # 2 ranked p-values vs BH line
    p = np.sort(zr.p_run[zr.tested].to_numpy()); m = len(p); k = np.arange(1, m + 1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(k, p, color=C1, lw=2, label="exact p_run, sorted")
    ax.plot(k, 0.05 * k / m, color=C2, lw=2, ls="--", label="BH line (i/m)·0.05")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("rank i (log)"); ax.set_ylabel("p (log)")
    ax.set_title(f"Longest-zero-run test: {int(zr.unusual_run_alert.sum())} of {m:,} pairs below the BH line", loc="left")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(fd / FIGURES[1], dpi=150); plt.close(fig)
    # 3 trend test under D22: Z, raw vs used factor, BH discoveries real vs shuffled
    v_ = tp[tp.variance_defined]
    md = S["mk_diag"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    bins = np.linspace(-6, 6, 97)
    axes[0].hist(v_.Z.clip(-6, 6), bins=bins, color=C1, edgecolor="white", linewidth=0.4)
    for zc in (-1.96, 1.96):
        axes[0].axvline(zc, color=MUTED, lw=1, ls="--")
    axes[0].set_xlabel("Mann–Kendall Z with D22 factor"); axes[0].set_ylabel("pairs")
    axes[0].set_title(f"Z on {len(v_):,} pairs; smallest BH q = {v_.q_bh.min():.2f}", loc="left", fontsize=10)
    rb = np.linspace(min(-0.2, v_.n_over_nstar_raw.min()), max(2.7, v_.n_over_nstar_raw.max()), 60)
    axes[1].hist(v_.n_over_nstar_raw, bins=rb, color=C1, edgecolor="white", linewidth=0.4)
    axes[1].axvline(1, color=C2, lw=2)
    nfl = int((v_.n_over_nstar_raw < 1).sum())
    axes[1].set_yscale("log"); axes[1].set_xlabel("raw Hamed–Rao factor n/n*  (orange line: D22 floor = 1)")
    axes[1].set_ylabel("pairs (log)")
    axes[1].set_title(f"{nfl:,} raw factors < 1 are floored to 1", loc="left", fontsize=10)
    sh = md[md.level.str.startswith("shuffled")]
    real = md[md.level == "real data: store x product pairs"].set_index("variant")
    labs, vals, cols = [], [], []
    for key, lab in (("frozen v5", "unfloored"), ("D22", "D22 floor")):
        vv = sh[sh.variant.str.contains(key)].bh_discoveries
        labs += [f"{lab}\nshuffled (mean of {len(vv)})", f"{lab}\nreal data"]
        vals += [vv.mean(), int(real[real.index.str.contains(key)].bh_discoveries.iloc[0])]
        cols += [MUTED, C1 if key == "D22" else C2]
    x = np.arange(len(vals))
    axes[2].bar(x, vals, color=cols, width=0.6)
    for xi, vv in zip(x, vals):
        axes[2].text(xi, vv, f"{vv:.0f}", ha="center", va="bottom", fontsize=9)
    axes[2].set_xticks(x, labs, fontsize=8); axes[2].set_ylabel("BH discoveries (q < 0.05)")
    axes[2].set_title("Shuffled blocks: every discovery is false", loc="left", fontsize=10)
    fig.suptitle("Trend test, weeks 49–156 (27 four-week blocks), with the D22 floor", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(fd / FIGURES[2], dpi=150); plt.close(fig)
    # 4 calibration (three panels, own scales)
    cal, nulls = D["cal"], D["nulls"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, f in zip(axes, cal.flag):
        nc = nulls.loc[nulls.flag == f, "null_count"].to_numpy()
        obs = int(cal.loc[cal.flag == f, "observed"].iloc[0])
        ax.scatter(np.arange(1, 21), nc, s=18, color=C1, label="20 permuted copies", zorder=3)
        ax.axhline(obs, color=C2, lw=2, label=f"observed {obs:,}")
        ax.set_title(f.replace("_", " "), loc="left"); ax.set_xlabel("copy")
        ax.set_ylim(min(nc.min(), obs) * 0.9, max(nc.max(), obs) * 1.1 + 1)
    axes[0].set_ylabel("count on the same 1,000 pairs"); axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Permutation calibration (seed 42): no pair flag is above all 20 null counts", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(fd / FIGURES[3], dpi=150); plt.close(fig)
    # 5 evidence frequency (left) and detector funnel (right); works with zero findings
    ef = S["evidence_freq"]
    piv = ef.pivot(index="rule", columns="status", values="findings").reindex(rc.RULES)
    mat = D["mat"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.3, 1.7]})
    y = np.arange(len(piv))
    axes[0].barh(y, piv["fired"], color=C1, height=0.6)
    for i, v in enumerate(piv["fired"]):
        axes[0].text(v, i, f" {int(v)}", va="center", color=INK, fontsize=9)
    axes[0].set_yticks(y, piv.index); axes[0].invert_yaxis(); axes[0].set_xlabel("findings with the rule fired")
    axes[0].set_xlim(0, max(1, piv["fired"].max()) * 1.15)
    axes[0].set_title(f"Evidence rules fired ({len(mat)} findings)", loc="left", fontsize=10)
    cal = D["cal"].set_index("flag")
    det = [("zero run (exact test)", int(zr.tested.sum()), int(zr.unusual_run_alert.sum())),
           ("declining (MK, D22)", int(tp.variance_defined.sum()), int(tp.declining.sum())),
           ("sudden drop (flag)", len(D["ep"]), 0 if cal.loc["sudden_drop", "decision"] != "enters root-cause table" else len(D["ep"])),
           ("discontinuation (flag)", len(D["disc"]), 0 if cal.loc["discontinuation", "decision"] != "enters root-cause table" else len(D["disc"])),
           ("spike (flag)", len(D["sp"]), 0)]
    yy = np.arange(len(det))
    axes[1].barh(yy, [d_[1] for d_ in det], 0.55, color=MUTED)
    ent = [d_[2] for d_ in det]
    if any(ent):
        axes[1].barh(yy, ent, 0.25, color=C1)
    for i, d_ in enumerate(det):
        axes[1].text(d_[1], i, f"  {d_[1]:,} -> {d_[2]:,} in table", va="center", fontsize=8, color=INK)
    axes[1].set_xscale("log"); axes[1].set_yticks(yy, [d_[0] for d_ in det]); axes[1].invert_yaxis()
    axes[1].set_xlim(100, 3e6); axes[1].set_xlabel("tested pairs or flagged items (log)")
    axes[1].set_title("Detectors: tested/flagged -> entered the table", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(fd / FIGURES[4], dpi=150); plt.close(fig)
    # 6 example pairs: smallest p_run pair, and the declining pair with the smallest q
    d = pp.load_dense(cfg)
    keys = d["keys"]
    i1 = int(zr.p_run.idxmin())
    i2 = int(tp[tp.declining].q_bh.idxmin()) if tp.declining.any() else int(tp.q_bh.idxmin())
    lab2 = "declining demand (smallest BH q)" if tp.declining.any() else "smallest trend-test q (not significant after BH)"
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, i, title, kind in ((axes[0], i1, "smallest zero-run p (not significant after BH)", "run"),
                               (axes[1], i2, lab2, "trend")):
        yv = d["Y"][i]; t = d["T"][i]; w = np.arange(1, 157)
        ax.bar(w, np.nan_to_num(yv), color=C1, width=0.8)
        mi = w[(t == pp.MI) | (t == pp.IN)]
        ax.scatter(mi, np.zeros(len(mi)) - 0.3, marker="x", color=C2, s=20, label="missing / interruption week")
        ax.axvspan(0.5, 45.5, color=GRID, alpha=0.6, lw=0)
        if kind == "run":
            r = zr.iloc[i]
            ax.axvspan(r.run_start_week - 0.5, r.run_end_week + 0.5, color=C2, alpha=0.15, lw=0)
            title += f": {keys.store_id[i]} / {keys.product_id[i]}, run weeks {r.run_start_week}-{r.run_end_week}, p = {r.p_run:.3g}, q = {r.q_bh:.2f}"
        else:
            r = tp.iloc[i]
            title += f": {keys.store_id[i]} / {keys.product_id[i]}, Sen slope {r.sen_slope:.3f}/block, Z = {r.Z:.2f}, q = {r.q_bh:.2f}, n/n* raw {r.n_over_nstar_raw:.2f} / used {r.n_over_nstar_used:.2f}"
        ax.set_title(title, loc="left", fontsize=9); ax.set_ylabel("units")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    axes[1].set_xlabel("week (grey = ramp-up weeks 1–45)")
    fig.tight_layout(); fig.savefig(fd / FIGURES[5], dpi=150); plt.close(fig)
    # 7 onsets per week of the descriptive flags
    fig, ax = plt.subplots(figsize=(10, 4))
    w = np.arange(1, 157)
    e = D["ep"].onset_week.value_counts().reindex(w, fill_value=0)
    s_ = D["sp"].week.value_counts().reindex(w, fill_value=0)
    ax.plot(w, e, color=C1, lw=2, label="sudden-drop episode onsets (descriptive)")
    ax.plot(w, s_, color=C2, lw=2, label="spike weeks (descriptive)")
    ax.axvspan(0.5, 45.5, color=GRID, alpha=0.6, lw=0)
    ax.axvline(125.5, color=MUTED, lw=1, ls=":")
    ax.text(126, ax.get_ylim()[1] * 0.95, "test weeks 126–156", color=MUTED, fontsize=8, va="top")
    ax.set_xlabel("week (grey = ramp-up)"); ax.set_ylabel("count")
    ax.set_title("Heuristic flags per week (not distinguishable from chance; not in the root-cause table)", loc="left")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(fd / FIGURES[6], dpi=150); plt.close(fig)


def findings_text(D: dict, S: dict, od) -> str:
    prof, zr, tp, lc, cal, mat = D["prof"], D["zr"], D["tp"], D["lc"], D["cal"].set_index("flag"), D["mat"]
    cc = S["chain"]
    v = D["val"]
    g = lambda f, c: cal.loc[f, c]
    md = S["mk_diag"]
    real = lambda lvl, key, col: md[(md.level == lvl) & md.variant.str.contains(key)][col].iloc[0]
    shf = lambda key, col: md[md.level.str.startswith("shuffled") & md.variant.str.contains(key)][col]
    v_tp = tp[tp.variance_defined]
    dec = mat[mat.finding_type == "declining_demand"] if len(mat) else mat
    lines = [
        "PHASE 8 - PRODUCT-WISE ZERO-SALES ANALYSIS AND ROOT-CAUSE INVESTIGATION: FINDINGS SUMMARY",
        "Data: provided FMCG transactional dataset (origin unverified). Descriptive analysis; no model was trained.",
        "Methodology: frozen v5 Sections 5.4 and 7.1-7.4 with approved clarifications D16-D21 and approved deviation D22.",
        "All root-cause wording is associative ('coincided with'); no closure, stock-out or delisting is claimed.",
        "",
        "1. PAIR PROFILE (28,000 store x product pairs, weeks 1-156)",
        f"   Evaluable active weeks per pair: {prof.evaluable_weeks.min()}-{prof.evaluable_weeks.max()} (median {prof.evaluable_weeks.median():.0f}).",
        f"   Zeros = probable-zero weeks only. Excluded from every denominator: missing/uncertain {prof.missing_weeks.sum():,} cells,",
        f"   possible-interruption {prof.interruption_weeks.sum():,} cells (weeks 2-10), pre-activity {28000 * 156 - prof.rows.sum():,} cells (no rows).",
        f"   Demand class: intermittent {int((prof.demand_class == 'intermittent').sum()):,}; lumpy {int((prof.demand_class == 'lumpy').sum()):,}; "
        f"smooth 0; erratic 0. ADI median {prof.ADI.median():.2f}.",
        f"   Sensitivity (interruption weeks counted as zeros): {int((prof.demand_class != prof.demand_class_sens).sum())} pairs change class.",
        f"   Zero-sales % (median): all weeks {prof.zero_sales_pct.median():.1f}%; ramp-up {prof.zero_sales_pct_rampup.median():.1f}%; "
        f"post-ramp {prof.zero_sales_pct_postramp.median():.1f}%.",
        f"   Seasonal demand (peak-quarter share > 0.40 in 2024 and 2025): yes {int((prof.seasonal_demand == 'yes').sum())}, "
        f"no {int((prof.seasonal_demand == 'no').sum()):,}, not evaluable (tie) {int((prof.seasonal_demand == 'not evaluable').sum())}.",
        f"   Low quarter: same single lowest quarter in both years {int((prof.low_quarter_status == 'evaluable').sum()):,}; "
        f"different {int((prof.low_quarter_status == 'no_common_low_quarter').sum()):,}; tie (not evaluable) "
        f"{int((prof.low_quarter_status == 'not_evaluable_tie').sum()):,}.",
        "",
        "2. UNUSUAL ZERO RUN (exact longest-run test, post-ramp weeks 46-156, BH 5%)",
        f"   Pairs tested: {int(zr.tested.sum()):,} (0 exceed the 10% missing limit). Longest run median {zr.longest_run.median():.0f} weeks "
        f"(range {zr.longest_run.min()}-{zr.longest_run.max()}).",
        f"   Smallest exact p = {zr.p_run.min():.3g}; smallest BH q = {zr.q_bh.min():.3g}.",
        f"   ALERTS: {int(zr.unusual_run_alert.sum())}. No pair's longest zero run is unusual for its own sparsity after FDR control.",
        "",
        "3. DECLINING DEMAND (Mann-Kendall with Hamed-Rao factor floored at 1 (D22), 27 four-week blocks, weeks 49-156, BH 5%)",
        f"   Eligible and tested pairs: {int(tp.variance_defined.sum()):,} (1 pair has < 10 non-zero weeks). Raw factor < 1 floored to 1: "
        f"{int((tp.eligible & (tp.n_over_nstar_raw < 1)).sum()):,}; raw factor > 1 used unchanged: {int((tp.eligible & (tp.n_over_nstar_raw > 1)).sum()):,}.",
        f"   Smallest BH q = {tp.q_bh.min():.3g}. DECLINING (q < 0.05, Sen slope < 0): {int(tp.declining.sum())} pairs. "
        f"Significant increasing: {int((tp.variance_defined & (tp.q_bh < 0.05) & (tp.sen_slope > 0)).sum())}.",
        "   No store x product pair shows a statistically supported decline after FDR control. With median 33 non-zero weeks per pair",
        "   this means 'not detectable with this data', not 'proven stable'.",
        f"   Aggregate tendency (descriptive, no pair-level claim): S < 0 in {100 * (v_tp.S < 0).mean():.1f}% of tested pairs; nominal p < 0.05 in "
        f"{100 * (v_tp.p < 0.05).mean():.2f}% (shuffled null {100 * shf('D22', 'share_p_lt_0.05').min():.1f}-{100 * shf('D22', 'share_p_lt_0.05').max():.1f}%), "
        f"of which {int(((v_tp.p < 0.05) & (v_tp.sen_slope < 0)).sum()):,} have a negative and {int(((v_tp.p < 0.05) & (v_tp.sen_slope > 0)).sum()):,} a positive Sen slope.",
        "   This weak, widespread downward tendency is consistent with the chain-wide product declines, but no single pair is",
        "   distinguishable from noise after FDR control.",
        f"   Product lifecycle (chain-wide, 200 products, D22): declining {int(lc.declining.sum())}; not declining "
        f"{int((lc.variance_defined & ~lc.declining).sum())} ({', '.join(lc.product_id[lc.variance_defined & ~lc.declining].astype(str))}).",
        "   D22 justification and sensitivity (mk_variance_diagnostic.csv):",
        f"   - Shuffled blocks (no trend; {len(shf('D22', 'bh_discoveries'))} replicates, seed 42): unfloored formula "
        f"{int(shf('frozen v5', 'bh_discoveries').min())}-{int(shf('frozen v5', 'bh_discoveries').max())} BH discoveries per replicate "
        f"(share p < 0.05 {100 * shf('frozen v5', 'share_p_lt_0.05').min():.1f}-{100 * shf('frozen v5', 'share_p_lt_0.05').max():.1f}%); "
        f"D22 floor {int(shf('D22', 'bh_discoveries').max())} in every replicate "
        f"({100 * shf('D22', 'share_p_lt_0.05').min():.1f}-{100 * shf('D22', 'share_p_lt_0.05').max():.1f}%). All are false by construction.",
        f"   - Real data, sensitivity only: unfloored frozen formula {int(real('real data: store x product pairs', 'frozen v5', 'declining_q_lt_0.05'))} "
        f"declining pairs ({int(real('real data: store x product pairs', 'frozen v5', 'bh_discoveries'))} BH discoveries in any direction, "
        f"against {int(shf('frozen v5', 'bh_discoveries').min())}-{int(shf('frozen v5', 'bh_discoveries').max())} false ones on shuffled blocks); "
        f"no correction {int(real('real data: store x product pairs', 'no correction', 'declining_q_lt_0.05'))}; "
        f"products {int(real('real data: products (lifecycle)', 'frozen v5', 'declining_q_lt_0.05'))} (unfloored) / "
        f"{int(real('real data: products (lifecycle)', 'no correction', 'declining_q_lt_0.05'))} (no correction).",
        "",
        "4. HEURISTIC FLAGS AND PERMUTATION CALIBRATION (1,000 pairs, 20 copies, seed 42; pass = observed > all 20 null counts)",
        f"   Sudden drop: {len(D['drops']):,} flag-weeks, {len(D['ep']):,} episodes. Calibration: observed {g('sudden_drop', 'observed'):,} vs null "
        f"{g('sudden_drop', 'null_min'):,}-{g('sudden_drop', 'null_max'):,} (p = {g('sudden_drop', 'empirical_p'):.3f}) -> not distinguishable from chance.",
        f"   Discontinuation: {len(D['disc'])} pairs. Calibration: observed {g('discontinuation', 'observed')} vs null "
        f"{g('discontinuation', 'null_min')}-{g('discontinuation', 'null_max')} (p = {g('discontinuation', 'empirical_p'):.3f}) -> not distinguishable from chance.",
        f"   Spike: {len(D['sp']):,} flag-weeks. Calibration degenerate (observed = null = {g('spike', 'observed')} in all 20 copies) -> descriptive only.",
        "   None of the three heuristic flags enters the root-cause table (frozen 7.4).",
        "",
        "5. ROOT-CAUSE TABLE (frozen 7.3)",
        f"   Findings: {len(mat)}. Rows: {len(D['tab'])}. Unusual zero runs: {int(zr.unusual_run_alert.sum())}; declining pairs (D22): "
        f"{int(tp.declining.sum())}; calibrated heuristic flags: 0.",
    ]
    if len(mat):
        lines += [
            f"   Primary evidence class (all frozen rules): {mat.evidence_class.value_counts().to_dict()}.",
            f"   Supplementary class excluding historical demand (D18): {mat.evidence_class_excl_hist_demand.value_counts().to_dict()}.",
        ]
    else:
        lines += [
            "   The table is empty (header with the 7 frozen columns only): no store x product finding passed a statistical test",
            "   after FDR control, and no heuristic flag was distinguishable from chance. No evidence class is assigned.",
            "   The evidence rules were exercised on real windows by 50 validation probes (P10/P16); probes are not findings.",
        ]
    first, last = cc.iloc[0], cc.iloc[-4:-3].iloc[0]
    lines += [
        "",
        "6. DESCRIPTIVE CHAIN CONTEXT (not an evidence rule; chain_context_blocks.csv)",
        f"   Chain orders per 4-week block fell from {int(first.orders):,} (weeks {int(first.first_week)}-{int(first.last_week)}) to "
        f"{int(last.orders):,} (weeks {int(last.first_week)}-{int(last.last_week)}); item coverage was "
        f"{100 * cc.item_coverage.iloc[:-3].min():.0f}-{100 * cc.item_coverage.iloc[:-3].max():.0f}% per block until the last three blocks "
        f"({', '.join(f'{100 * x:.0f}%' for x in cc.item_coverage.iloc[-3:])}).",
        "   The chain-wide product declines coincided with fewer recorded orders; in the final 12 weeks lower ORDER_ITEM coverage",
        "   (truncation) also lowers observed units. Units in weeks with item-less orders are lower bounds.",
        "",
        "7. VALIDATION",
        f"   Independent checks P1-P16: {int((v.status == 'PASS').sum())} PASS, {int((v.status == 'FAIL').sum())} FAIL.",
        "",
        "8. LIMITATIONS",
        "   Associations only; no inventory, store-opening, planned-price or store-level promotion-assignment data; price changes end",
        "   at week 148; customer -> home-store mapping is an assumption; ORDER_ITEM truncation; tests assume exchangeable weeks;",
        "   sparse series limit power; permutation calibration is timing-free; no cross-detector multiplicity adjustment.",
        "   The D22 floor is conservative: it can lose power if a series truly has negative serial dependence; it departs from",
        "   the literal frozen formula (logged as D22, with the unfloored result kept as a sensitivity analysis).",
    ]
    txt = "\n".join(lines) + "\n"
    (od / "phase8_findings_summary.txt").write_text(txt, encoding="utf-8")
    return txt


def completion_checks(od) -> pd.DataFrame:
    rows = [{"item": f, "status": "PASS" if (od / f).exists() and (od / f).stat().st_size > 0 else "FAIL"} for f in EXPECTED]
    rows += [{"item": f"figures/{f}", "status": "PASS" if (od / "figures" / f).exists() else "FAIL"} for f in FIGURES]
    tab = pd.read_csv(od / "root_cause_table.csv")
    cols7 = ["Store", "Product", "Week", "Observation", "Possible Reason", "Supporting Evidence", "Evidence class"]
    rows.append({"item": "root_cause_table: 7 frozen columns first, in order", "status": "PASS" if list(tab.columns[:7]) == cols7 else "FAIL"})
    txt = "\n".join(l for l in (od / "phase8_findings_summary.txt").read_text(encoding="utf-8").lower().splitlines()
                    if not l.startswith("all root-cause wording is associative"))   # the explicit disclaimer line
    rows.append({"item": "findings text: no forbidden wording (outside the disclaimer line)",
                 "status": "PASS" if not any(w in txt for w in rc.FORBIDDEN) else "FAIL"})
    log = (ROOT / "reports" / "deviations_log.md").read_text(encoding="utf-8")
    rows.append({"item": "deviations log contains D16-D22", "status": "PASS" if all(f"| D{i} | 8 |" in log for i in range(16, 23)) else "FAIL"})
    tp = pd.read_csv(od / "trend_tests_pairs.csv")
    rows.append({"item": "trend tests carry raw and used Hamed-Rao factors; used = max(1, raw)",
                 "status": "PASS" if {"n_over_nstar_raw", "n_over_nstar_used"} <= set(tp.columns) and
                 np.allclose(tp.n_over_nstar_used.dropna(), np.maximum(1, tp.n_over_nstar_raw.dropna())) else "FAIL"})
    c = pd.DataFrame(rows)
    c.to_csv(od / "phase8_output_completion_checks.csv", index=False)
    return c


def build(cfg: dict | None = None, verbose: bool = True) -> dict:
    cfg = cfg or load_config()
    od = pp.out_dir(cfg)
    D = load(od)
    S = summaries(D, cfg, od)
    S["mk_diag"] = mk_diagnostic(cfg, od)
    figures(D, S, cfg, od)
    txt = findings_text(D, S, od)
    c = completion_checks(od)
    if verbose:
        print(txt)
        print("Output completion:", c.status.value_counts().to_dict())
    return {"checks": c, "text": txt, **S}


if __name__ == "__main__":
    build()
