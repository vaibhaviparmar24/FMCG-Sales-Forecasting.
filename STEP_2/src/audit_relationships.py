"""Phase 2 - Dataset audit, part B: relationships, truncation and coverage.

Weeks are defined Sunday-Saturday because EXTERNAL_FACTOR.factor_date is
always a Sunday and ORDER dates run Sun 2023-02-26 .. Sat 2026-02-21.
Outputs tables to outputs/audit/tables and figures to outputs/audit/figures.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TAB = ROOT / "outputs" / "audit" / "tables"
FIG = ROOT / "outputs" / "audit" / "figures"
for p in (TAB, FIG):
    p.mkdir(parents=True, exist_ok=True)
R = {}  # summary facts written to audit_summary.json


def rd(name, **kw):
    return pd.read_csv(RAW / f"{name}.csv", **kw)


def week_start(d: pd.Series) -> pd.Series:
    """Sunday that starts the week containing date d."""
    return (d - pd.to_timedelta((d.dt.dayofweek + 1) % 7, unit="D")).dt.normalize()


cat, ch, mch = rd("CATEGORY"), rd("CHANNEL"), rd("MARKETING_CHANNEL")
prod, store, promo = rd("PRODUCT"), rd("STORE"), rd("PROMOTION", parse_dates=["start_date", "end_date"])
price, cust = rd("PRICE_CHANGE"), rd("CUSTOMER", parse_dates=["signup_date"])
ext = rd("EXTERNAL_FACTOR", parse_dates=["factor_date"])
tick = rd("SUPPORT_TICKET", parse_dates=["created_date"])
touch = rd("CAMPAIGN_TOUCH", parse_dates=["touch_date"])
order = rd("ORDER").rename(columns={"year": "src_year", "week": "src_week"})
order["order_date"] = pd.to_datetime(order["order_date"], format="%d-%m-%Y")
item = rd("ORDER_ITEM")
sess = rd("SESSION", usecols=["session_id", "customer_id", "session_start", "referrer"], parse_dates=["session_start"])

# ---------------------------------------------------------------- 1. foreign keys
def fk(child, ccol, parent, pcol, label):
    c = child[ccol].dropna()
    miss = ~c.isin(parent[pcol])
    return {"relationship": label, "child_rows_checked": len(c), "orphans": int(miss.sum()),
            "orphan_examples": ", ".join(c[miss].astype(str).unique()[:5])}

fks = [
    fk(prod, "category_id", cat, "category_id", "PRODUCT.category_id -> CATEGORY"),
    fk(order, "customer_id", cust, "customer_id", "ORDER.customer_id -> CUSTOMER"),
    fk(order, "store_id", store, "store_id", "ORDER.store_id -> STORE"),
    fk(order, "channel_id", ch, "channel_id", "ORDER.channel_id -> CHANNEL"),
    fk(item, "order_id", order, "order_id", "ORDER_ITEM.order_id -> ORDER"),
    fk(item, "product_id", prod, "product_id", "ORDER_ITEM.product_id -> PRODUCT"),
    fk(item, "promo_id", promo, "promo_id", "ORDER_ITEM.promo_id -> PROMOTION"),
    fk(price, "product_id", prod, "product_id", "PRICE_CHANGE.product_id -> PRODUCT"),
    fk(ext, "store_id", store, "store_id", "EXTERNAL_FACTOR.store_id -> STORE"),
    fk(tick, "customer_id", cust, "customer_id", "SUPPORT_TICKET.customer_id -> CUSTOMER"),
    fk(touch, "customer_id", cust, "customer_id", "CAMPAIGN_TOUCH.customer_id -> CUSTOMER"),
    fk(touch, "channel", mch, "channel_name", "CAMPAIGN_TOUCH.channel -> MARKETING_CHANNEL.channel_name"),
    fk(sess, "customer_id", cust, "customer_id", "SESSION.customer_id -> CUSTOMER"),
]
pd.DataFrame(fks).to_csv(TAB / "foreign_keys.csv", index=False)

# ---------------------------------------------------------------- 2. ORDER_ITEM truncation
order["onum"] = order["order_id"].str[3:].astype(int)
item["onum"] = item["order_id"].str[3:].astype(int)
item["inum"] = item["order_item_id"].str[2:].astype(int)
orders_with_items = order["order_id"].isin(item["order_id"])
last_item_order = item["onum"].max()
no_item = order[~orders_with_items]
R["truncation"] = {
    "order_item_rows": len(item),
    "excel_row_limit_minus_header": 1048576 - 1,
    "order_item_id_max": int(item["inum"].max()),
    "order_item_id_gaps": int(item["inum"].max() - len(item)),
    "order_id_max": int(order["onum"].max()),
    "order_id_gaps": int(order["onum"].max() - len(order)),
    "last_order_number_with_items": int(last_item_order),
    "orders_total": len(order),
    "orders_with_items": int(orders_with_items.sum()),
    "orders_without_items": int((~orders_with_items).sum()),
    "orders_without_items_and_number_le_last": int((no_item["onum"] <= last_item_order).sum()),
    "orders_without_items_and_number_gt_last": int((no_item["onum"] > last_item_order).sum()),
    "order_dates_of_orders_after_cutoff_min": str(order.loc[order.onum > last_item_order, "order_date"].min().date()),
    "order_dates_of_orders_after_cutoff_max": str(order.loc[order.onum > last_item_order, "order_date"].max().date()),
    "file_line_endings": "CRLF (saved by Excel/Windows)",
}
# is order_id chronological?
corr = order[["onum"]].assign(t=order.order_date.astype("int64")).corr(method="spearman").iloc[0, 1]
R["truncation"]["spearman_orderid_vs_date"] = round(float(corr), 4)

order["week"] = week_start(order["order_date"])
wk = order.groupby("week").agg(orders=("order_id", "size"), with_items=("order_id", lambda s: s.isin(item.order_id).sum()))
wk["share_with_items"] = wk.with_items / wk.orders
wk.to_csv(TAB / "weekly_orders_item_coverage.csv")
R["truncation"]["share_with_items_by_year"] = wk.groupby(wk.index.year).apply(lambda d: round(d.with_items.sum() / d.orders.sum(), 4)).to_dict()
R["truncation"]["share_with_items_by_channel"] = order.assign(h=orders_with_items).groupby("channel_id").h.mean().round(4).to_dict()
R["truncation"]["first_week_share_with_items_below_95pct"] = str(wk[wk.share_with_items < 0.95].index.min().date()) if (wk.share_with_items < 0.95).any() else None
R["truncation"]["weeks_with_share_below_95pct"] = int((wk.share_with_items < 0.95).sum())

fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(wk.index, wk.share_with_items * 100)
ax.set_ylabel("% orders with item rows"); ax.set_title("ORDER_ITEM coverage of ORDER by week"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "order_item_coverage_by_week.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------- 3. date / calendar consistency
iso = order["order_date"].dt.isocalendar()
R["calendar"] = {
    "order_year_week_matches_iso": float(((iso.year.astype(int) == order.src_year) & (iso.week.astype(int) == order.src_week)).mean()),
    "order_dates_unique": int(order.order_date.nunique()),
    "order_date_min": str(order.order_date.min().date()), "order_date_max": str(order.order_date.max().date()),
    "order_date_min_weekday": order.order_date.min().day_name(), "order_date_max_weekday": order.order_date.max().day_name(),
    "weeks_sun_sat": int(order.week.nunique()),
    "ext_dates_all_sunday": bool((ext.factor_date.dt.dayofweek == 6).all()),
    "ext_weeks": int(ext.factor_date.nunique()),
    "ext_rows_per_store_week_max": int(ext.groupby(["store_id", "factor_date"]).size().max()),
    "ext_complete_grid": bool(len(ext) == ext.store_id.nunique() * ext.factor_date.nunique()),
    "orders_before_customer_signup": int((order.merge(cust[["customer_id", "signup_date"]], on="customer_id")
                                          .eval("order_date < signup_date")).sum()),
}
ext_iso = ext.factor_date.dt.isocalendar()
R["calendar"]["ext_year_week_matches_iso_of_sunday"] = float(((ext_iso.year == ext.year) & (ext_iso.week == ext.week)).mean())

# ---------------------------------------------------------------- 4. duplicates in transactional files
odup = order.drop(columns=["order_id", "onum", "week"]).duplicated(keep=False)
idup = item.drop(columns=["order_item_id", "inum", "onum"]).duplicated(keep=False)
pdup = price.duplicated(["product_id", "year", "week"], keep=False)
R["duplicates"] = {
    "orders_identical_except_id_rows": int(odup.sum()),
    "order_items_identical_except_id_rows": int(idup.sum()),
    "order_items_same_order_and_product": int(item.duplicated(["order_id", "product_id"], keep=False).sum()),
    "price_change_duplicate_product_year_week": int(pdup.sum()),
    "products_with_duplicate_sku_name": prod[prod.sku_name.duplicated(keep=False)].sort_values("sku_name")[["product_id", "sku_name"]].values.tolist(),
}

# ---------------------------------------------------------------- 5. invalid / suspicious values
words = prod.sku_name.str.extract(r" - (\w+) \(")[0]
odd = prod[(prod.category_id.isin(["CAT005", "CAT007", "CAT008"])) & words.isin(["Chocolate", "Vanilla", "Masala"])]
R["validity"] = {
    "quantity_values": item.quantity.value_counts().sort_index().to_dict(),
    "item_discount_negative": int((item.item_discount < 0).sum()),
    "item_discount_positive_without_promo": int(((item.item_discount > 0) & item.promo_id.isna()).sum()),
    "item_discount_zero_with_promo": int(((item.item_discount == 0) & item.promo_id.notna()).sum()),
    "promo_end_before_start": int((promo.end_date < promo.start_date).sum()),
    "promo_discount_by_type": promo.groupby("promo_type").discount_value.agg(["min", "max", "count"]).to_dict("index"),
    "price_nonpositive": int((price.unit_price <= 0).sum()),
    "implausible_flavour_examples": odd.sku_name.head(6).tolist(),
    "implausible_flavour_count": len(odd),
}
# promo used outside its validity window?
it = item.merge(order[["order_id", "order_date", "store_id", "channel_id", "week"]], on="order_id", how="inner")
pi = it.dropna(subset=["promo_id"]).merge(promo, on="promo_id")
inside = (pi.order_date >= pi.start_date) & (pi.order_date <= pi.end_date)
R["validity"]["promo_lines"] = len(pi)
R["validity"]["promo_lines_outside_promo_window"] = int((~inside).sum())
R["validity"]["promo_lines_outside_window_pct"] = round(100 * float((~inside).mean()), 2)

# ---------------------------------------------------------------- 6. price coverage
price["wk"] = pd.to_datetime(price.year.astype(str) + "-" + price.week.astype(str) + "-1", format="%G-%V-%u") - pd.Timedelta(days=1)
pc = price.groupby("product_id").agg(changes=("unit_price", "size"), first=("wk", "min"), last=("wk", "max"),
                                     pmin=("unit_price", "min"), pmax=("unit_price", "max"))
pc.to_csv(TAB / "price_coverage_by_product.csv")
R["price"] = {
    "rows": len(price), "products_covered": int(price.product_id.nunique()),
    "years": sorted(price.year.unique().tolist()),
    "changes_per_product_min_median_max": [int(pc.changes.min()), float(pc.changes.median()), int(pc.changes.max())],
    "first_price_week_min_max": [str(pc["first"].min().date()), str(pc["first"].max().date())],
    "last_price_week_min_max": [str(pc["last"].min().date()), str(pc["last"].max().date())],
    "products_with_price_before_first_sales_week": int((pc["first"] <= order.week.min()).sum()),
    "note": "Rows are price-change events (sparse); a weekly price needs forward-fill from the last change.",
}

# ---------------------------------------------------------------- 7. weekly sales coverage
weeks = pd.Index(sorted(order.week.unique()), name="week")
valid_until = order.loc[order.onum <= last_item_order, "week"].max()  # last week reliably covered
R["coverage"] = {"weeks_total": len(weeks), "first_week": str(weeks.min().date()), "last_week": str(weeks.max().date())}

# store-week activity from ORDER (complete) vs item-level sales (possibly truncated)
sw_orders = order.groupby(["store_id", "week"]).size().rename("orders")
sw_items = it.groupby(["store_id", "week"]).quantity.sum().rename("units")
grid_sw = pd.MultiIndex.from_product([store.store_id, weeks], names=["store_id", "week"])
sw = pd.DataFrame(index=grid_sw).join(sw_orders).join(sw_items).fillna({"orders": 0, "units": 0})
R["coverage"]["store_weeks_total"] = len(sw)
R["coverage"]["store_weeks_with_no_orders"] = int((sw.orders == 0).sum())
first_store_week = order.groupby("store_id").week.min()
R["coverage"]["stores_first_order_week_min_max"] = [str(first_store_week.min().date()), str(first_store_week.max().date())]
sw.reset_index().to_csv(TAB / "store_week_orders_units.csv", index=False)

# product coverage
pw = it.groupby(["product_id", "week"]).quantity.sum()
R["coverage"]["products_sold"] = int(it.product_id.nunique())
R["coverage"]["product_weeks_with_sales_pct"] = round(100 * len(pw) / (200 * len(weeks)), 2)

# store-product-week: classify each cell of the full grid
spw = it.groupby(["store_id", "product_id", "week"]).quantity.sum()
R["coverage"]["store_product_pairs_possible"] = 140 * 200
R["coverage"]["store_product_pairs_with_any_sale"] = int(spw.reset_index()[["store_id", "product_id"]].drop_duplicates().shape[0])
n_cells = 140 * 200 * len(weeks)
R["coverage"]["store_product_week_cells"] = n_cells
R["coverage"]["store_product_week_cells_with_sales"] = len(spw)
R["coverage"]["store_product_week_cells_with_sales_pct"] = round(100 * len(spw) / n_cells, 3)

# classify empty cells (counted, not materialised in full)
sw_flag = sw.reset_index()
sw_flag["store_active"] = sw_flag.orders > 0
sw_flag["after_truncation"] = sw_flag.week > valid_until
sw_flag = sw_flag.merge(first_store_week.rename("first_week"), on="store_id")
sw_flag["before_first_order"] = sw_flag.week < sw_flag.first_week
sales_cells_per_sw = spw.groupby(["store_id", "week"]).size().rename("prod_cells_with_sales")
sw_flag = sw_flag.merge(sales_cells_per_sw, on=["store_id", "week"], how="left").fillna({"prod_cells_with_sales": 0})
sw_flag["empty_cells"] = 200 - sw_flag.prod_cells_with_sales
cls = np.select(
    [sw_flag.before_first_order, sw_flag.after_truncation, ~sw_flag.store_active],
    ["pre_first_observed_order", "missing_after_item_truncation", "store_week_without_any_order"],
    default="zero_sales_store_active")
sw_flag["empty_class"] = cls
empty_summary = sw_flag.groupby("empty_class").empty_cells.sum().rename("store_product_week_cells").reset_index()
empty_summary.loc[len(empty_summary)] = ["has_sales", len(spw)]
empty_summary["pct_of_grid"] = (100 * empty_summary.store_product_week_cells / n_cells).round(3)
empty_summary.to_csv(TAB / "store_product_week_cell_classes.csv", index=False)
R["coverage"]["last_week_with_complete_items"] = str(valid_until.date())

# ---------------------------------------------------------------- 8. intermittency (store-product, before truncation week)
# demand intervals over weeks where the store was active and items are complete
active_weeks = sw_flag[(sw_flag.store_active) & (~sw_flag.after_truncation)][["store_id", "week"]]
n_active = active_weeks.groupby("store_id").size()
s = spw.reset_index()
s = s[s.week <= valid_until]
g = s.groupby(["store_id", "product_id"]).quantity
ip = pd.DataFrame({"nonzero_weeks": g.size(), "mean_nonzero": g.mean(), "std_nonzero": g.std(ddof=0)})
ip = ip.join(n_active.rename("active_weeks"), on="store_id")
ip["ADI"] = ip.active_weeks / ip.nonzero_weeks
ip["CV2"] = (ip.std_nonzero / ip.mean_nonzero) ** 2
ip["class"] = np.select([(ip.ADI < 1.32) & (ip.CV2 < 0.49), (ip.ADI < 1.32), (ip.CV2 < 0.49)],
                        ["smooth", "erratic", "intermittent"], default="lumpy")
ip.to_csv(TAB / "store_product_intermittency.csv")
R["intermittency"] = {"pairs": len(ip), "class_counts": ip["class"].value_counts().to_dict(),
                      "ADI_median": round(float(ip.ADI.median()), 2), "nonzero_share_median": round(float((1 / ip.ADI).median()), 3)}

# aggregated levels: how sparse is each candidate forecasting level?
def level_sparsity(keys):
    t = it[it.week <= valid_until].groupby(keys + ["week"]).quantity.sum()
    groups = t.reset_index()[keys].drop_duplicates()
    nweeks = (weeks <= valid_until).sum()
    return {"series": len(groups), "weeks": int(nweeks), "nonzero_cells": len(t),
            "nonzero_pct": round(100 * len(t) / (len(groups) * nweeks), 2),
            "mean_units_per_nonzero_cell": round(float(t.mean()), 2)}

it = it.merge(prod[["product_id", "category_id"]], on="product_id").merge(store[["store_id", "store_state"]], on="store_id")
R["levels"] = {
    "store_x_product": level_sparsity(["store_id", "product_id"]),
    "store_x_category": level_sparsity(["store_id", "category_id"]),
    "product_total": level_sparsity(["product_id"]),
    "category_x_channel": level_sparsity(["category_id", "channel_id"]),
    "state_x_category": level_sparsity(["store_state", "category_id"]),
    "store_total": level_sparsity(["store_id"]),
    "category_total": level_sparsity(["category_id"]),
}

# ---------------------------------------------------------------- 9. weekly totals + auxiliary coverage
tot = it.groupby("week").quantity.sum()
ordw = order.groupby("week").size()
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax[0].plot(ordw.index, ordw.values); ax[0].set_ylabel("orders"); ax[0].set_title("Weekly orders (ORDER.csv, complete)")
ax[1].plot(tot.index, tot.values, color="C1"); ax[1].set_ylabel("units"); ax[1].set_title("Weekly units sold (ORDER_ITEM.csv joined)")
for a in ax:
    a.axvline(valid_until, ls="--", color="grey"); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "weekly_orders_and_units.png", dpi=130); plt.close(fig)

catw = it[it.week <= valid_until].merge(cat, on="category_id").groupby(["week", "category_name"]).quantity.sum().unstack()
fig, ax = plt.subplots(figsize=(10, 4.5))
catw.plot(ax=ax, lw=1); ax.set_title("Weekly units by category (complete weeks)"); ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "weekly_units_by_category.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(np.clip(ip.ADI, 0, 20), bins=40); ax.axvline(1.32, color="red", ls="--")
ax.set_xlabel("ADI (weeks between sales, clipped at 20)"); ax.set_ylabel("store-product pairs")
ax.set_title("Demand intermittency at store x product level"); fig.tight_layout()
fig.savefig(FIG / "intermittency_adi_hist.png", dpi=130); plt.close(fig)

aux = {
    "SESSION": week_start(sess.session_start), "CAMPAIGN_TOUCH": week_start(touch.touch_date),
    "SUPPORT_TICKET": week_start(tick.created_date), "CUSTOMER_signup": week_start(cust.signup_date),
}
R["aux_coverage"] = {k: {"first_week": str(v.min().date()), "last_week": str(v.max().date()), "weeks": int(v.nunique())} for k, v in aux.items()}
R["aux_coverage"]["sessions_have_store_or_product"] = False
R["aux_coverage"]["campaign_touch_has_store_or_product"] = False

# promo coverage
R["promo"] = {
    "promos": len(promo), "types": promo.promo_type.value_counts().to_dict(),
    "promos_used_in_items": int(item.promo_id.nunique()),
    "item_lines_with_promo_pct": round(100 * item.promo_id.notna().mean(), 2),
    "promo_has_product_or_store_scope": False,
    "promo_window_days_min_median_max": [int((promo.end_date - promo.start_date).dt.days.min()),
                                         float((promo.end_date - promo.start_date).dt.days.median()),
                                         int((promo.end_date - promo.start_date).dt.days.max())],
}

# channel-store consistency
cs = order.groupby(["store_id", "channel_id"]).size().unstack(fill_value=0)
R["channel"] = {"stores_selling_in_all_4_channels": int((cs > 0).all(axis=1).sum()),
                "store_type_vs_channel_example": order.merge(store, on="store_id").groupby(["store_type", "channel_id"]).size().unstack().head(5).to_dict("index")}

(TAB / "audit_summary.json").write_text(json.dumps(R, indent=2, default=str))
print(json.dumps(R, indent=1, default=str))
print(pd.DataFrame(fks).to_string())
print(empty_summary.to_string())
