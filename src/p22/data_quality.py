"""Phase 22 Step 2 - read-only data-quality investigation (raw files are only read; nothing is reconstructed).
Run: python -m src.p22.data_quality -> outputs/p22/data_quality/*"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.models import common as cm
from src.p22.common import P, log

O = P / "data_quality"
O.mkdir(exist_ok=True)
R = cm.ROOT / "data/raw"


def main():
    f = {}
    oi = pd.read_csv(R / "ORDER_ITEM.csv")
    od = pd.read_csv(R / "ORDER.csv")
    f["order_item_rows"] = len(oi)
    f["order_item_rows_equals_spreadsheet_limit_1048575"] = len(oi) == 1048575
    f["orders"] = len(od)
    f["orders_with_items"] = int(oi.order_id.nunique())
    f["orders_without_items"] = int(len(od) - oi.order_id.nunique())
    f["share_orders_without_items"] = 1 - oi.order_id.nunique() / len(od)
    f["order_item_ids_unique"] = bool(oi.order_item_id.is_unique)
    f["duplicate_order_item_rows_exact"] = int(oi.duplicated().sum())
    f["duplicate_order_product_pairs"] = int(oi.duplicated(["order_id", "product_id"]).sum())
    f["order_ids_unique"] = bool(od.order_id.is_unique)
    f["quantity_le_0"] = int((oi.quantity <= 0).sum())
    f["quantity_quantiles"] = oi.quantity.quantile([0.5, 0.9, 0.99, 1.0]).to_dict()
    f["negative_discounts"] = int((oi.item_discount < 0).sum())
    f["item_rows_with_promo_id_share"] = float(oi.promo_id.notna().mean())
    f["order_items_referencing_unknown_orders"] = int((~oi.order_id.isin(od.order_id)).sum())
    # where are the missing-item orders? (ids are not chronological by construction is checked)
    od["has_items"] = od.order_id.isin(oi.order_id)
    od["date"] = pd.to_datetime(od.order_date, format="%d-%m-%Y")
    num = od.order_id.str[3:].astype(int)
    f["spearman_order_number_vs_date"] = float(spearmanr(num, od.date.astype("int64"))[0])
    f["max_order_number_with_items"] = int(oi.order_id.str[3:].astype(int).max())
    f["share_missing_items_above_that_number"] = float((~od.has_items[num > f["max_order_number_with_items"]]).mean())
    f["orders_without_items_below_that_number"] = int((~od.has_items[num <= f["max_order_number_with_items"]]).sum())

    sw = pd.read_parquet(cm.ROOT / "data/processed/store_week.parquet")
    cov = sw[sw.orders > 0]
    byw = cov.groupby("week").agg(orders=("orders", "sum"), with_items=("orders_with_items", "sum"))
    byw["coverage"] = byw.with_items / byw.orders
    byw.reset_index().to_csv(O / "item_coverage_by_week.csv", index=False)
    f["coverage_weeks_1_113_mean"] = float(byw.loc[:113, "coverage"].mean())
    f["coverage_weeks_114_125_mean"] = float(byw.loc[114:125, "coverage"].mean())
    f["coverage_min_week"] = [int(byw.coverage.idxmin()), float(byw.coverage.min())]
    st = cov[cov.week <= 125].groupby("store_id").agg(orders=("orders", "sum"), with_items=("orders_with_items", "sum"))
    st["coverage"] = st.with_items / st.orders
    st.reset_index().to_csv(O / "item_coverage_by_store_weeks_1_125.csv", index=False)
    f["store_coverage_range_weeks_1_125"] = [float(st.coverage.min()), float(st.coverage.max())]

    p = pd.read_parquet(cm.ROOT / "data/processed/panel_store_category.parquet")
    p125 = p[p.week <= 125]
    zl = p125.zclass_label.value_counts(normalize=True)
    zl.rename("share").reset_index().to_csv(O / "zero_missing_classification_weeks_1_125.csv", index=False)
    f["zclass_share_weeks_1_125"] = zl.round(4).to_dict()
    Y = cm.load_level()["Y"]
    f["missing_store_category_week_share"] = {"weeks_1_89": float(np.isnan(Y[:, :89]).mean()), "weeks_90_113": float(np.isnan(Y[:, 89:113]).mean()),
                                              "weeks_114_125": float(np.isnan(Y[:, 113:125]).mean())}
    f["missing_means_unknown_not_zero"] = "Y is NaN for missing classes (masked in training and evaluation); never set to 0"
    f["panel_duplicates_store_category_week"] = int(p.duplicated(["store_id", "category_id", "week"]).sum())
    fa = sw.groupby("store_id").first_active_week.first()
    f["store_first_active_week"] = {"min": int(fa.min()), "median": float(fa.median()), "max": int(fa.max()),
                                    "stores_active_after_week_45": int((fa > 45).sum())}
    hist = p[p.week <= 113].groupby(["store_id", "category_id"]).first_sale_week.first()
    f["series_history_weeks_at_fold3_start"] = (113 - hist + 1).describe().round(1).to_dict()

    promo = pd.read_csv(R / "PROMOTION.csv")
    price = pd.read_csv(R / "PRICE_CHANGE.csv")
    f["promotion_columns"] = list(promo.columns)
    f["promotion_store_specific"] = "store_id" in promo.columns
    f["promotions"] = len(promo)
    f["price_change_columns"] = list(price.columns)
    f["price_store_specific"] = "store_id" in price.columns
    f["price_products_covered"] = int(price.product_id.nunique())
    f["price_change_rows"] = len(price)
    f["products"] = int(pd.read_csv(R / "PRODUCT.csv").product_id.nunique())
    # link: store coverage vs ENS21 validation store bias (diagnosis output)
    d = P / "diagnosis" / "by_store_id.csv"
    if d.exists():
        b = pd.read_csv(d).merge(st.reset_index(), on="store_id")
        cw = cov[cov.week.between(114, 125)].groupby("store_id").agg(o=("orders", "sum"), w=("orders_with_items", "sum"))
        b = b.merge((cw.w / cw.o).rename("coverage_114_125").reset_index(), on="store_id")
        r1 = spearmanr(b.coverage_114_125, b.Bias)
        r2 = spearmanr(b.coverage_114_125, b.WAPE)
        f["store_coverage_114_125_vs_ENS21_bias_spearman"] = [float(r1[0]), float(r1[1])]
        f["store_coverage_114_125_vs_ENS21_wape_spearman"] = [float(r2[0]), float(r2[1])]
        # growth: store total units weeks 102-113 vs 90-101 vs validation bias
        Yf = cm.load_level()["YF"]
        k = cm.load_level()["keys"].astype({"store_id": str})
        tot = pd.DataFrame(Yf, index=k.store_id).groupby(level=0).sum()
        g = (tot.iloc[:, 101:113].sum(1) / tot.iloc[:, 89:101].sum(1)).rename("growth_102_113_vs_90_101")
        b = b.merge(g.reset_index().rename(columns={"index": "store_id"}), on="store_id")
        r3 = spearmanr(b.growth_102_113_vs_90_101, b.Bias)
        f["store_recent_growth_vs_ENS21_bias_spearman"] = [float(r3[0]), float(r3[1])]
        b.to_csv(O / "store_bias_vs_coverage_growth.csv", index=False)
    log("data_quality", f)


if __name__ == "__main__":
    print(cm.verify_approved()); main(); print(cm.verify_approved())
