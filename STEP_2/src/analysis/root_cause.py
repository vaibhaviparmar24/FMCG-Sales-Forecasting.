"""Phase 8 step 3 - evidence checks (frozen 7.2) and the automatic root-cause table (frozen 7.3), with D16-D21.

Findings that enter the table (frozen 7.4):
  * unusual zero run   (exact longest-run test, BH 5%)
  * declining demand   (Hamed-Rao Mann-Kendall, BH 5%)
  * pair sudden drop / discontinuation signal ONLY if their permutation calibration passed.
Spikes are descriptive only (degenerate calibration, D19). Trend tests use the D22 floor n/n*_used = max(1, n/n*_raw).

Rule statuses: fired / not fired / not evaluable / not applicable; inventory is always
"insufficient evidence - no inventory data". Wording is associative ("coincided with"), never causal.

Run:  python -m src.analysis.root_cause
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis import product_patterns as pp
from src.utils.config import ROOT, load_config

RULES = ("seasonality", "historical_demand", "price_change", "promotion", "marketing", "external",
         "customers", "lifecycle", "inventory")
PRICE_RISE = 0.05            # frozen 7.2: price rose >= 5%
PROMO_MULT = 2.0             # prior promo share >= 2 x share during
MARKETING_RATIO = 0.50       # converted touches fell >= 50%
CUSTOMER_RATIO = 0.70        # distinct customers fell >= 30%
PRIOR_WEEKS, FINDING_MAX = 8, 8
PRICE_LOOKBACK = 4
LAST_PRICE_WEEK = 148        # last observable PRICE_CHANGE effective week (plan section 0)
INVENTORY_TEXT = "Insufficient evidence - no inventory data"
FORBIDDEN = ("caused", "because of", "due to", "led to", "resulted in", "closure", "closed", "stock-out",
             "stockout", "out of stock", "delisted", "confirmed")
APPLICABLE = {   # applicability matrix (plan 2.6); n/e entries are evaluated and come out "not evaluable"
    "unusual_zero_run": set(RULES),
    "declining_demand": {"historical_demand", "lifecycle", "inventory"},
    "sudden_drop": set(RULES),
    "discontinuation": set(RULES),
}
LABEL = {"unusual_zero_run": "zero run", "declining_demand": "declining demand",
         "sudden_drop": "sudden drop", "discontinuation": "discontinuation signal"}


# ----------------------------------------------------------------------------------------------------------
# Store-level weekly context
# ----------------------------------------------------------------------------------------------------------
def home_store_mapping(orders: pd.DataFrame) -> pd.DataFrame:
    """Customer -> home store for every week w from the customer's first order week to 156 (V5-C1).
    Home store at w = most frequent store in the customer's orders with week <= w; ties -> the store of the most
    recent order (order_date, then order_id). Uses only orders <= w."""
    o = orders[["customer_id", "store_id", "week", "order_date", "order_id"]].sort_values(
        ["customer_id", "order_date", "order_id"], kind="mergesort")
    out_c, out_w, out_s = [], [], []
    cust = o.customer_id.to_numpy()
    store = o.store_id.to_numpy()
    week = o.week.to_numpy().astype(int)
    starts = np.flatnonzero(np.r_[True, cust[1:] != cust[:-1]])
    ends = np.r_[starts[1:], len(o)]
    for s0, e0 in zip(starts, ends):
        counts, last = {}, {}
        seq = 0
        for i in range(s0, e0):
            seq += 1
            st = store[i]
            counts[st] = counts.get(st, 0) + 1
            last[st] = seq                           # order position = (order_date, order_id) recency
            if i == e0 - 1 or week[i + 1] != week[i]:
                home = max(counts, key=lambda k: (counts[k], last[k]))
                out_c.append(cust[i]); out_w.append(week[i]); out_s.append(home)
    ch = pd.DataFrame({"customer_id": out_c, "week": out_w, "home_store": out_s})
    # expand to every week until 156 (forward fill between order weeks)
    first = ch.groupby("customer_id").week.min()
    full = pd.DataFrame({"customer_id": np.repeat(first.index.to_numpy(), pp.N_WEEKS - first.to_numpy() + 1)})
    full["week"] = np.concatenate([np.arange(w, pp.N_WEEKS + 1) for w in first.to_numpy()])
    full = full.merge(ch, on=["customer_id", "week"], how="left")
    full["home_store"] = full.groupby("customer_id").home_store.ffill()
    full["week"] = full.week.astype(np.int16)
    return full


def store_context(cfg: dict, stores: np.ndarray) -> dict:
    inter, proc = ROOT / cfg["paths"]["interim"], ROOT / cfg["paths"]["processed"]
    spos = {s: i for i, s in enumerate(stores)}
    S = len(stores)
    sw = pd.read_parquet(proc / "store_week.parquet")
    sw["store_id"] = sw.store_id.astype(str)
    active = np.zeros((S, pp.N_WEEKS), dtype=bool)
    r, c = sw.store_id.map(spos).to_numpy(), sw.week.to_numpy().astype(int) - 1
    active[r, c] = (~sw.pre_activity.to_numpy()) & (sw.orders.to_numpy() > 0)
    orders = pd.read_parquet(inter / "orders.parquet")
    for col in ("customer_id", "store_id", "order_id"):
        orders[col] = orders[col].astype(str)
    cust = orders.groupby(["store_id", "week"]).customer_id.nunique()
    customers = np.zeros((S, pp.N_WEEKS))
    customers[cust.index.get_level_values(0).map(spos).to_numpy(), cust.index.get_level_values(1).to_numpy() - 1] = cust.to_numpy()
    home = home_store_mapping(orders)
    ct = pd.read_parquet(inter / "campaign_touch.parquet", columns=["customer_id", "outcome", "week"])
    ct = ct[ct.outcome == "Converted"].assign(customer_id=lambda x: x.customer_id.astype(str))
    ct = ct.merge(home, on=["customer_id", "week"], how="inner")          # unmapped customers drop out
    mk = ct.groupby(["home_store", "week"]).size()
    touches = np.zeros((S, pp.N_WEEKS))
    touches[mk.index.get_level_values(0).map(spos).to_numpy(), mk.index.get_level_values(1).to_numpy() - 1] = mk.to_numpy()
    ex = pd.read_parquet(inter / "external_weekly.parquet")
    ex["store_id"] = ex.store_id.astype(str)
    hol, temp, rain = (np.full((S, pp.N_WEEKS), np.nan) for _ in range(3))
    r, c = ex.store_id.map(spos).to_numpy(), ex.week.to_numpy().astype(int) - 1
    hol[r, c] = ex.is_holiday.astype(float).to_numpy()
    temp[r, c] = ex.temp_c.to_numpy()
    rain[r, c] = ex.rainfall_mm.to_numpy()
    pct = {k: (np.nanpercentile(v, 5, axis=1), np.nanpercentile(v, 95, axis=1)) for k, v in (("temp", temp), ("rain", rain))}
    return {"spos": spos, "active": active, "customers": customers, "touches": touches, "home": home,
            "holiday": hol, "temp": temp, "rain": rain, "pct": pct, "touches_converted_mapped": len(ct)}


def line_arrays(cfg: dict, keys: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    ol = pd.read_parquet(ROOT / cfg["paths"]["interim"] / "order_lines.parquet",
                         columns=["store_id", "product_id", "week", "has_promo"])
    ol["store_id"], ol["product_id"] = ol.store_id.astype(str), ol.product_id.astype(str)
    g = ol.groupby(["store_id", "product_id", "week"]).agg(lines=("has_promo", "size"), promo=("has_promo", "sum")).reset_index()
    g = g.merge(keys[["store_id", "product_id", "pair"]], on=["store_id", "product_id"], how="inner")
    lines = np.zeros((len(keys), pp.N_WEEKS), dtype=np.int32)
    promo = np.zeros((len(keys), pp.N_WEEKS), dtype=np.int32)
    lines[g.pair.to_numpy(), g.week.to_numpy() - 1] = g.lines.to_numpy()
    promo[g.pair.to_numpy(), g.week.to_numpy() - 1] = g.promo.to_numpy()
    return lines, promo


def price_table(cfg: dict) -> dict:
    pc = pd.read_parquet(ROOT / cfg["paths"]["interim"] / "price_changes.parquet",
                         columns=["product_id", "effective_week", "unit_price"])
    pc["product_id"] = pc.product_id.astype(str)
    pc = pc.sort_values(["product_id", "effective_week"])
    pc["prev_price"] = pc.groupby("product_id").unit_price.shift()
    pc["pct_change"] = pc.unit_price / pc.prev_price - 1
    return {p: g for p, g in pc.groupby("product_id")}


# ----------------------------------------------------------------------------------------------------------
# Evidence rules
# ----------------------------------------------------------------------------------------------------------
def windows(w0: int, e: int, s: int, ctx: dict) -> dict:
    prior = np.arange(w0 - PRIOR_WEEKS, w0)
    complete = bool(prior.min() >= 1 and ctx["active"][s, prior - 1].all())
    fin = np.arange(w0, min(e, w0 + FINDING_MAX - 1) + 1)
    fin_act = fin[ctx["active"][s, fin - 1]]
    return {"prior": prior, "prior_complete": complete, "finding": fin_act, "finding_weeks": len(fin_act)}


def evaluate_finding(f: dict, ctx: dict, prof_row: pd.Series, lines: np.ndarray, promo: np.ndarray,
                     prices: dict, lifecycle: pd.DataFrame, quarter: np.ndarray) -> dict:
    """Return {rule: (status, value_text, phrase_if_fired)} for one finding."""
    ftype, pair, w0, e = f["finding_type"], f["pair"], f["w0"], f["end_week"]
    s = ctx["spos"][f["store_id"]]
    res = {}
    win = windows(w0, e, s, ctx) if ftype != "declining_demand" else None
    for rule in RULES:
        if rule not in APPLICABLE[ftype]:
            res[rule] = ("not applicable", "", "")
            continue
        if rule == "inventory":
            res[rule] = ("insufficient evidence", INVENTORY_TEXT, "")
        elif rule == "historical_demand":
            adi = prof_row.ADI
            if np.isnan(adi):
                res[rule] = ("not evaluable", "ADI undefined", "")
            else:
                fired = adi > pp.ADI_CUT
                res[rule] = ("fired" if fired else "not fired", f"ADI = {adi:.2f}",
                             f"an intermittent demand pattern (ADI = {adi:.2f} > 1.32; ADI is a demand-pattern "
                             f"descriptor, not proof of a root cause)")
        elif rule == "lifecycle":
            lc = lifecycle.loc[f["product_id"]]
            if not lc.variance_defined:
                why = ("Hamed-Rao variance non-positive (n/n* <= 0)" if bool(lc.get("eligible", False))
                       else "product not eligible for the Mann-Kendall test")
                res[rule] = ("not evaluable", why, "")
            else:
                txt = f"chain MK q = {lc.q_bh:.4f}, Sen slope = {lc.sen_slope:.2f} units per 4-week block"
                res[rule] = ("fired" if lc.declining else "not fired", txt,
                             f"a significant chain-wide decline of the product ({txt})")
        elif rule == "seasonality":
            st = prof_row.low_quarter_status
            qw = int(quarter[w0 - 1])
            if st.startswith("not_evaluable"):
                res[rule] = ("not evaluable", f"low quarter {st.replace('not_evaluable_', '')}", "")
            elif st == "no_common_low_quarter":
                res[rule] = ("not fired", "lowest quarter differs between 2024 and 2025", "")
            else:
                lq = int(prof_row.low_quarter)
                res[rule] = ("fired" if qw == lq else "not fired", f"onset in Q{qw}; low quarter Q{lq}",
                             f"the pair's lowest-sales quarter (Q{lq}) in both 2024 and 2025")
        elif rule == "price_change":
            lo, hi = w0 - PRICE_LOOKBACK, w0 - 1
            if hi > LAST_PRICE_WEEK:
                res[rule] = ("not evaluable", f"window weeks {lo}-{hi} extends past week {LAST_PRICE_WEEK} (no price data)", "")
            else:
                g = prices.get(f["product_id"])
                ch = g[(g.effective_week >= lo) & (g.effective_week <= hi)] if g is not None else pd.DataFrame()
                if len(ch) == 0:
                    res[rule] = ("not fired", f"no price change in weeks {lo}-{hi}", "")
                else:
                    known = ch.dropna(subset=["prev_price"])
                    rise = known[known["pct_change"] >= PRICE_RISE]
                    if len(rise):
                        r0 = rise.sort_values("pct_change", ascending=False).iloc[0]
                        res[rule] = ("fired", f"+{100 * r0["pct_change"]:.1f}% effective week {int(r0.effective_week)}",
                                     f"a {100 * r0["pct_change"]:.1f}% price increase effective in week {int(r0.effective_week)}")
                    elif len(known) == 0:
                        res[rule] = ("not evaluable", "price change without a preceding price", "")
                    else:
                        res[rule] = ("not fired", f"max change {100 * known["pct_change"].max():+.1f}% in weeks {lo}-{hi}", "")
        elif rule == "external":
            hol, t, r_ = ctx["holiday"][s, w0 - 1], ctx["temp"][s, w0 - 1], ctx["rain"][s, w0 - 1]
            if np.isnan(hol) or np.isnan(t) or np.isnan(r_):
                res[rule] = ("not evaluable", "external value missing at onset", "")
            else:
                t5, t95 = ctx["pct"]["temp"][0][s], ctx["pct"]["temp"][1][s]
                r5, r95 = ctx["pct"]["rain"][0][s], ctx["pct"]["rain"][1][s]
                parts = []
                if hol == 1:
                    parts.append(f"a holiday week (week {w0})")
                if t < t5 or t > t95:
                    parts.append(f"temperature {t:.1f} C outside the store's 5th-95th percentile ({t5:.1f}-{t95:.1f} C)")
                if r_ < r5 or r_ > r95:
                    parts.append(f"rainfall {r_:.1f} mm outside the store's 5th-95th percentile ({r5:.1f}-{r95:.1f} mm)")
                val = f"holiday={bool(hol)}, temp={t:.1f} C [P5 {t5:.1f}, P95 {t95:.1f}], rain={r_:.1f} mm [P5 {r5:.1f}, P95 {r95:.1f}]"
                res[rule] = ("fired" if parts else "not fired", val, " and ".join(parts))
        else:   # comparison rules: promotion, marketing, customers
            if not win["prior_complete"]:
                res[rule] = ("not evaluable", f"prior window weeks {w0 - 8}-{w0 - 1} incomplete", "")
                continue
            if win["finding_weeks"] == 0:
                res[rule] = ("not evaluable", "no active week in the finding window", "")
                continue
            P, F = win["prior"] - 1, win["finding"] - 1
            if rule == "promotion":
                lp, lf = lines[pair, P].sum(), lines[pair, F].sum()
                if lp == 0 or lf == 0:
                    res[rule] = ("not evaluable", f"lines: prior {lp}, during {lf} (both must be >= 1)", "")
                else:
                    sp_, sf = promo[pair, P].sum() / lp, promo[pair, F].sum() / lf
                    # 0 >= 2 x 0 is not a fall in promo availability, so a prior share of 0 never fires
                    res[rule] = ("fired" if sp_ > 0 and sp_ >= PROMO_MULT * sf else "not fired",
                                 f"promo-line share prior {sp_:.2f} ({lp} lines), during {sf:.2f} ({lf} lines)",
                                 f"a fall in the store-product promo-line share from {sp_:.0%} to {sf:.0%}")
            else:
                arr = ctx["touches"] if rule == "marketing" else ctx["customers"]
                ratio_thr = MARKETING_RATIO if rule == "marketing" else CUSTOMER_RATIO
                mp, mf = arr[s, P].mean(), arr[s, F].mean()
                what = ("Converted campaign touches of the store's home customers" if rule == "marketing"
                        else "distinct ordering customers at the store")
                if mp == 0:
                    res[rule] = ("not evaluable", f"prior mean of {what} = 0", "")
                else:
                    res[rule] = ("fired" if mf <= ratio_thr * mp else "not fired",
                                 f"weekly mean prior {mp:.2f}, during {mf:.2f} (ratio {mf / mp:.2f})",
                                 f"a fall in {what} from {mp:.2f} to {mf:.2f} per week")
    res["_window"] = win
    return res


# ----------------------------------------------------------------------------------------------------------
# Findings and the table
# ----------------------------------------------------------------------------------------------------------
def collect_findings(P: dict, cal: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    keys = P["dense"]["keys"]
    pair_of = {(s, p): i for i, s, p in zip(keys.pair, keys.store_id, keys.product_id)}
    rows = []
    zr = P["zero_runs"]
    for r in zr[zr.unusual_run_alert].itertuples():
        rows.append({"finding_type": "unusual_zero_run", "store_id": r.store_id, "product_id": r.product_id,
                     "w0": int(r.run_start_week), "end_week": int(r.run_end_week), "p_or_q": r.q_bh,
                     "detail": {"L": int(r.longest_run), "p": r.p_run, "q": r.q_bh, "n_runs_at_max": int(r.n_runs_at_max)}})
    tp = P["trend_pairs"]
    for r in tp[tp.declining].itertuples():
        rows.append({"finding_type": "declining_demand", "store_id": r.store_id, "product_id": r.product_id,
                     "w0": pp.MK_WINDOW[0], "end_week": pp.MK_WINDOW[1], "p_or_q": r.q_bh,
                     "detail": {"slope": r.sen_slope, "q": r.q_bh, "Z": r.Z, "n_blocks": int(r.n_blocks)}})
    passed = set(cal.loc[cal.decision == "enters root-cause table", "flag"])
    if "sudden_drop" in passed:
        dr = P["drops"].set_index(["store_id", "product_id", "week"])
        for r in P["episodes"].itertuples():
            fw = dr.loc[(r.store_id, r.product_id, r.onset_week)]
            rows.append({"finding_type": "sudden_drop", "store_id": r.store_id, "product_id": r.product_id,
                         "w0": int(r.onset_week), "end_week": int(r.end_week), "p_or_q": np.nan,
                         "detail": {"now": fw.S_now, "prev": fw.S_prev, "n": int(r.n_flag_weeks)}})
    if "discontinuation" in passed:
        for r in P["discontinuation"].itertuples():
            rows.append({"finding_type": "discontinuation", "store_id": r.store_id, "product_id": r.product_id,
                         "w0": int(r.run_start_week), "end_week": pp.N_WEEKS, "p_or_q": np.nan,
                         "detail": {"k": int(r.trailing_zero_run), "thr": r.threshold_3xADI}})
    f = pd.DataFrame(rows, columns=["finding_type", "store_id", "product_id", "w0", "end_week", "p_or_q", "detail"])
    f["pair"] = [pair_of[(s, p)] for s, p in zip(f.store_id, f.product_id)]
    f.insert(0, "finding_id", [f"F{i:05d}" for i in range(1, len(f) + 1)])
    f["period"] = pp.period_of(f.w0) if len(f) else []
    f["split"] = pp.split_of(f.w0, cfg) if len(f) else []
    if len(f):   # a declining-demand finding covers the whole tested window 49-156 (train and test weeks)
        f.loc[f.finding_type == "declining_demand", "split"] = "train+test"
    return f


def observation_text(f: dict) -> str:
    d, t = f["detail"], f["finding_type"]
    if t == "unusual_zero_run":
        return (f"0 units in {d['L']} consecutive weeks (weeks {f['w0']}-{f['end_week']}) while the store had orders; "
                f"the longest zero run is unusual for this pair's own sparsity (exact p = {d['p']:.2e}, BH q = {d['q']:.4f})")
    if t == "declining_demand":
        return (f"Declining demand over weeks 49-156: Mann-Kendall with Hamed-Rao correction on {d['n_blocks']} "
                f"non-overlapping 4-week blocks, Sen slope {d['slope']:.3f} units per 4-week block, Z = {d['Z']:.2f}, "
                f"BH q = {d['q']:.4f}")
    if t == "sudden_drop":
        return (f"{d['now']:.0f} units in weeks {f['w0'] - 7}-{f['w0']} versus {d['prev']:.0f} in the previous 8 weeks "
                f"(below 40%); flagged in {d['n']} consecutive weeks")
    return (f"No sale in the last {d['k']} weeks (weeks {f['w0']}-156), more than 3 x ADI = {d['thr']:.1f}, "
            f"while the store had orders in every one of those weeks")


def build_table(F: pd.DataFrame, ev: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    tab, mat = [], []
    for f in F.to_dict("records"):
        res = ev[f["finding_id"]]
        win = res["_window"]
        fired = [r for r in RULES if res[r][0] == "fired"]
        fired_x = [r for r in fired if r != "historical_demand"]
        nev = [r for r in RULES if res[r][0] == "not evaluable"]
        label = LABEL[f["finding_type"]]
        reason = (f"The {label} coincided with " + "; and with ".join(res[r][2] for r in fired) + "."
                  if fired else "No available evidence rule coincided with this finding.")
        support = " | ".join(f"{r}: {res[r][0]}" + (f" ({res[r][1]})" if res[r][1] else "") for r in RULES)
        cls = "Possible explanation" if fired else "Insufficient evidence"
        cls_x = "Possible explanation" if fired_x else "Insufficient evidence"
        obs = observation_text(f)
        common = {"finding_id": f["finding_id"], "finding_type": f["finding_type"], "end_week": f["end_week"],
                  "period": f["period"], "split": f["split"], "p_or_q": f["p_or_q"],
                  "detector_status": ("statistical test, BH 5%" if f["finding_type"] in ("unusual_zero_run", "declining_demand")
                                      else "heuristic flag, calibration passed"),
                  "rules_fired": ";".join(fired), "rules_not_evaluable": ";".join(nev)}
        tab.append({"Store": f["store_id"], "Product": f["product_id"], "Week": f["w0"], "Observation": obs,
                    "Possible Reason": "Not applicable (observed fact)", "Supporting Evidence": "Sales history (approved Phase 5 panel)",
                    "Evidence class": "Observed fact", **common, "row_type": "observed_fact",
                    "evidence_class_excl_hist_demand": "Observed fact"})
        tab.append({"Store": f["store_id"], "Product": f["product_id"], "Week": f["w0"], "Observation": obs,
                    "Possible Reason": reason, "Supporting Evidence": support, "Evidence class": cls, **common,
                    "row_type": "assessment", "evidence_class_excl_hist_demand": cls_x})
        m = {"finding_id": f["finding_id"], "finding_type": f["finding_type"], "store_id": f["store_id"],
             "product_id": f["product_id"], "w0": f["w0"], "end_week": f["end_week"],
             "prior_window_complete": (win["prior_complete"] if win else np.nan),
             "finding_window_weeks": (win["finding_weeks"] if win else np.nan)}
        for r in RULES:
            m[f"{r}_status"], m[f"{r}_value"] = res[r][0], res[r][1]
        m["evidence_class"], m["evidence_class_excl_hist_demand"] = cls, cls_x
        mat.append(m)
    cols7 = ["Store", "Product", "Week", "Observation", "Possible Reason", "Supporting Evidence", "Evidence class"]
    extra = ["finding_id", "finding_type", "end_week", "period", "split", "p_or_q", "detector_status", "rules_fired",
             "rules_not_evaluable", "row_type", "evidence_class_excl_hist_demand"]
    tab = pd.DataFrame(tab, columns=cols7 + extra)                    # header-only table when there are no findings
    mcols = ["finding_id", "finding_type", "store_id", "product_id", "w0", "end_week", "prior_window_complete",
             "finding_window_weeks"] + [f"{r}_{x}" for r in RULES for x in ("status", "value")] + \
            ["evidence_class", "evidence_class_excl_hist_demand"]
    for col in ("Observation", "Possible Reason", "Supporting Evidence"):
        if len(tab):
            low = tab[col].str.lower()
            assert not any(low.str.contains(w, regex=False).any() for w in FORBIDDEN), f"forbidden wording in {col}"
    return tab, pd.DataFrame(mat, columns=mcols)


def run(cfg: dict | None = None, P: dict | None = None, cal: pd.DataFrame | None = None, verbose: bool = True) -> dict:
    cfg = cfg or load_config()
    od = pp.out_dir(cfg)
    if P is None:
        P = pp.run(cfg, verbose=False)
    if cal is None:
        cal = pd.read_csv(od / "permutation_calibration_pair_flags.csv")
    keys = P["dense"]["keys"]
    stores = np.sort(keys.store_id.unique())
    ctx = store_context(cfg, stores)
    ctx["home"].to_parquet(od / "home_store_mapping_weekly.parquet", index=False)
    lines, promo = line_arrays(cfg, keys)
    prices = price_table(cfg)
    lifecycle = P["lifecycle"].set_index("product_id")
    quarter = pp.week_quarter()
    F = collect_findings(P, cal, cfg)
    prof = P["profile"]
    ev = {f["finding_id"]: evaluate_finding(f, ctx, prof.iloc[f["pair"]], lines, promo, prices, lifecycle, quarter)
          for f in F.to_dict("records")}
    tab, mat = build_table(F, ev)
    tab.to_csv(od / "root_cause_table.csv", index=False)
    mat.to_csv(od / "evidence_matrix.csv", index=False)
    if verbose:
        print("Findings:", F.finding_type.value_counts().to_dict())
        if len(mat):
            print("Primary evidence class:", mat.evidence_class.value_counts().to_dict())
            print("Supplementary (excl. historical demand):", mat.evidence_class_excl_hist_demand.value_counts().to_dict())
    return {"findings": F, "table": tab, "matrix": mat, "ctx": ctx, "lines": lines, "promo": promo, "prices": prices,
            "evaluations": ev}


if __name__ == "__main__":
    run()
