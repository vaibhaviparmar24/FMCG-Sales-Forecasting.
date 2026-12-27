"""Phase 3 verification checks (data audit only, no modelling).

1. Series start weeks: store first-order week and store x category first-sale week.
2. Support for q_{s,c} and q_{s,p} (share of a store's item-observed TRAINING orders
   containing a category / product) used by the missing-items zero rule.
3. Distribution of k_{s,w} (orders without item rows per store-week).
4. Exchangeability screen: do item-less orders differ from item-observed orders on
   fields available in ORDER.csv (channel, payment, weekday, store type, year)?
Outputs: outputs/audit/tables/phase3_checks.json and supporting CSVs.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[1]
RAW, TAB = ROOT / "data" / "raw", ROOT / "outputs" / "audit" / "tables"
WEEK0 = pd.Timestamp("2023-02-26")          # week index 1
TRAIN_END = 125                              # weeks 1..125 = training (fixed split)

order = pd.read_csv(RAW / "ORDER.csv", usecols=["order_id", "order_date", "store_id", "channel_id", "payment_type"])
order["d"] = pd.to_datetime(order.order_date, format="%d-%m-%Y")
order["w"] = ((order.d - WEEK0).dt.days // 7 + 1).astype(int)           # Sun-Sat week index
item = pd.read_csv(RAW / "ORDER_ITEM.csv", usecols=["order_id", "product_id", "quantity"])
prod = pd.read_csv(RAW / "PRODUCT.csv", usecols=["product_id", "category_id"])
store = pd.read_csv(RAW / "STORE.csv")
item = item.merge(prod, on="product_id")
order["has_items"] = order.order_id.isin(item.order_id)
R = {}

# ---- 1. series start weeks
first_order = order.groupby("store_id").w.min()
it = item.merge(order[["order_id", "store_id", "w"]], on="order_id")
first_sc = it.groupby(["store_id", "category_id"]).w.min()
R["store_first_order_week_counts"] = first_order.value_counts().sort_index().to_dict()
R["store_category_series"] = int(len(first_sc))
R["store_category_first_sale_week_counts"] = first_sc.value_counts().sort_index().to_dict()
R["store_category_first_sale_week_max"] = int(first_sc.max())
R["claim_all_series_start_by_week4__store_activity_definition"] = bool(first_order.max() <= 4)
R["claim_all_series_start_by_week4__first_sale_definition"] = bool(first_sc.max() <= 4)
lag = (first_sc - first_order.reindex(first_sc.index.get_level_values(0)).values)
R["weeks_between_store_first_order_and_category_first_sale"] = lag.describe().round(2).to_dict()
R["min_training_weeks_from_store_activity_start"] = int(TRAIN_END - first_order.max() + 1)
first_sc.rename("first_sale_week").reset_index().to_csv(TAB / "store_category_first_sale_week.csv", index=False)

# ---- 2. support for q (training weeks only, item-observed orders)
tr_orders = order[(order.w <= TRAIN_END) & order.has_items]
N_s = tr_orders.groupby("store_id").size().rename("N_s")
tr_it = it[it.w <= TRAIN_END]
n_sc = tr_it.groupby(["store_id", "category_id"]).order_id.nunique().rename("n_sc")
grid_sc = pd.MultiIndex.from_product([store.store_id, sorted(prod.category_id.unique())], names=["store_id", "category_id"])
q_sc = pd.DataFrame(index=grid_sc).join(n_sc).fillna(0).join(N_s, on="store_id")
q_sc["q"] = q_sc.n_sc / q_sc.N_s
n_sp = tr_it.groupby(["store_id", "product_id"]).order_id.nunique().rename("n_sp")
grid_sp = pd.MultiIndex.from_product([store.store_id, prod.product_id], names=["store_id", "product_id"])
q_sp = pd.DataFrame(index=grid_sp).join(n_sp).fillna(0).join(N_s, on="store_id")
q_sp["q"] = q_sp.n_sp / q_sp.N_s
R["N_s_item_observed_training_orders_per_store"] = N_s.describe().round(1).to_dict()
R["q_store_category"] = {"pairs": len(q_sc), "q_zero_pairs": int((q_sc.n_sc == 0).sum()),
                         "n_sc_lt_10": int((q_sc.n_sc < 10).sum()), "q_describe": q_sc.q.describe().round(4).to_dict()}
R["q_store_product"] = {"pairs": len(q_sp), "q_zero_pairs": int((q_sp.n_sp == 0).sum()),
                        "n_sp_lt_5": int((q_sp.n_sp < 5).sum()), "n_sp_describe": q_sp.n_sp.describe().round(2).to_dict(),
                        "q_describe": q_sp.q.describe().round(5).to_dict()}
q_sc.reset_index().to_csv(TAB / "q_support_store_category.csv", index=False)

# ---- 3. k per store-week (all 156 weeks; ORDER is complete)
k = order[~order.has_items].groupby(["store_id", "w"]).size()
sw = order.groupby(["store_id", "w"]).size().rename("orders").to_frame().join(k.rename("k")).fillna({"k": 0})
R["k_store_week"] = {"store_weeks_with_orders": len(sw), "share_k_ge_1": round(float((sw.k >= 1).mean()), 4),
                     "k_describe": sw.k.describe().round(2).to_dict(),
                     "share_k_ge_1_train": round(float((sw[sw.index.get_level_values(1) <= TRAIN_END].k >= 1).mean()), 4),
                     "share_k_ge_1_test": round(float((sw[sw.index.get_level_values(1) > TRAIN_END].k >= 1).mean()), 4)}

# ---- 4. exchangeability screen on ORDER fields
o = order.merge(store[["store_id", "store_type"]], on="store_id")
o["weekday"] = o.d.dt.dayofweek
o["year"] = o.d.dt.year
ex = {}
for col in ["channel_id", "payment_type", "weekday", "store_type", "year", "store_id"]:
    tab = pd.crosstab(o[col], o.has_items)
    chi2, p, dof, _ = chi2_contingency(tab)
    n = tab.values.sum()
    cramers_v = float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))
    ex[col] = {"chi2": round(float(chi2), 1), "dof": int(dof), "p": float(p), "cramers_v": round(cramers_v, 4)}
R["exchangeability_screen_itemless_vs_observed_orders"] = ex

(TAB / "phase3_checks.json").write_text(json.dumps(R, indent=1, default=str))
print(json.dumps(R, indent=1, default=str))
