"""Phase 22 report tables from saved outputs only. Run: python -m src.p22.tables -> outputs/p22/report/*.csv"""
import json

import pandas as pd

from src.p22.common import P

O = P / "report"
O.mkdir(exist_ok=True)
DG = P / "diagnosis"


def r4(df):
    return df.round(4)


def main():
    log = {r["step"]: r for r in map(json.loads, open(P / "experiment_log.jsonl"))}
    r4(pd.read_csv(DG / "overall.csv")[["seed", "n", "WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias"]]).to_csv(O / "diag_overall.csv", index=False)
    c = ["WAPE", "MAE", "RMSE", "Bias", "actual_share", "abs_error_share", "over_forecast_share"]
    r4(pd.read_csv(DG / "by_store_id.csv")[["store_id"] + c].head(15)).to_csv(O / "diag_stores_top15.csv", index=False)
    st = pd.read_csv(DG / "by_store_id.csv")
    r4(st.sort_values("WAPE", ascending=False)[["store_id"] + c].head(10)).to_csv(O / "diag_stores_highest_wape.csv", index=False)
    r4(st[["WAPE", "Bias"]].describe().T.reset_index().rename(columns={"index": "metric"})).to_csv(O / "diag_store_distribution.csv", index=False)
    r4(pd.read_csv(DG / "by_category_id.csv")[["category_id"] + c]).to_csv(O / "diag_categories.csv", index=False)
    for by, nm in (("hgroup", "horizon"), ("volume_tercile", "volume"), ("demand_class", "demand_class"), ("zero_share_band", "zero_share"),
                   ("max_zero_run_band", "zero_run"), ("coverage_band", "coverage")):
        t = pd.read_csv(DG / f"by_{by}.csv").rename(columns={by: "group"})
        r4(t[["group", "n"] + c]).to_csv(O / f"diag_{nm}.csv", index=False)
    ser = pd.read_csv(DG / "by_series.csv")
    r4(ser[["store_id", "category_id", "WAPE", "MAE", "Bias", "abs_error_share", "mean_units", "zero_share", "demand_class"]].head(15)).to_csv(O / "diag_series_top15.csv", index=False)
    r4(pd.read_csv(DG / "error_concentration.csv")).to_csv(O / "diag_concentration.csv", index=False)
    r4(pd.read_csv(DG / "series_wape_correlates.csv")).to_csv(O / "diag_correlates.csv", index=False)
    dq = log["data_quality"]
    facts = [("ORDER_ITEM rows (= spreadsheet limit 1,048,575)", dq["order_item_rows"], "verified"),
             ("Orders without any item row", f'{dq["orders_without_items"]} ({dq["share_orders_without_items"]:.2%})', "verified"),
             ("Missing-item orders = every order numbered above ORD00334894", f'{dq["share_missing_items_above_that_number"]:.0%} of those; 0 below', "verified"),
             ("Order number vs order date (Spearman)", round(dq["spearman_order_number_vs_date"], 3), "verified: truncation is not time-ordered"),
             ("Item coverage weeks 1-113 / 114-125", f'{dq["coverage_weeks_1_113_mean"]:.3f} / {dq["coverage_weeks_114_125_mean"]:.3f}', "verified"),
             ("Store item coverage range (weeks 1-125)", f'{dq["store_coverage_range_weeks_1_125"][0]:.3f}-{dq["store_coverage_range_weeks_1_125"][1]:.3f}', "verified"),
             ("Missing store-category-weeks (1-89 / 90-113 / 114-125)", " / ".join(f"{v:.2%}" for v in dq["missing_store_category_week_share"].values()), "verified; masked, never zero"),
             ("Zero/missing classes weeks 1-125", "; ".join(f"{k} {v:.1%}" for k, v in dq["zclass_share_weeks_1_125"].items()), "verified (Phase 5 rules)"),
             ("Exact duplicate order-item rows / duplicate (order, product) pairs", f'{dq["duplicate_order_item_rows_exact"]} / {dq["duplicate_order_product_pairs"]}', "verified; pairs have distinct item ids (hypothesis: separate lines, e.g. promo split)"),
             ("Quantities <= 0 / max quantity", f'{dq["quantity_le_0"]} / {dq["quantity_quantiles"]["1.0"]:.0f}', "verified"),
             ("Panel duplicates (store, category, week)", dq["panel_duplicates_store_category_week"], "verified"),
             ("Store first active week (min/median/max)", f'{dq["store_first_active_week"]["min"]}/{dq["store_first_active_week"]["median"]:.0f}/{dq["store_first_active_week"]["max"]}', "verified"),
             ("Series history at fold-3 start (weeks, min/median)", f'{dq["series_history_weeks_at_fold3_start"]["min"]:.0f}/{dq["series_history_weeks_at_fold3_start"]["50%"]:.0f}', "verified"),
             ("Promotions store-specific? / price store-specific?", f'{dq["promotion_store_specific"]} / {dq["price_store_specific"]}', "verified: chain-wide only"),
             ("Order-item lines with a promo id", f'{dq["item_rows_with_promo_id_share"]:.1%}', "verified"),
             ("Store coverage vs ENS21 store bias (Spearman, p)", f'{dq["store_coverage_114_125_vs_ENS21_bias_spearman"][0]:.2f} (p={dq["store_coverage_114_125_vs_ENS21_bias_spearman"][1]:.2f})', "weak; not significant at 5 %"),
             ("Store recent growth vs ENS21 store bias (Spearman, p)", f'{dq["store_recent_growth_vs_ENS21_bias_spearman"][0]:.2f} (p={dq["store_recent_growth_vs_ENS21_bias_spearman"][1]:.2f})', "not significant")]
    pd.DataFrame(facts, columns=["item", "value", "status"]).to_csv(O / "data_quality_facts.csv", index=False)
    F = pd.read_csv(P / "features/feature_experiments_summary.csv").rename(columns={"1": "fold1", "2": "fold2", "3": "fold3"})
    r4(F).to_csv(O / "features_summary.csv", index=False)
    M = pd.read_csv(P / "models/candidates_mean_over_seeds.csv")
    M["candidate"] = M.candidate.str.replace(" (in-sample on fold 3; info only)", " (in-sample)", regex=False)
    r4(M).to_csv(O / "models_mean.csv", index=False)
    S = pd.read_csv(P / "models/selection_rule_check.csv")
    S.columns = ["candidate", "fold3 dWAPE", "fold2 dWAPE", "i size", "ii all seeds", "iii fold2", "iv CI", "v breadth", "fold3 WAPE", "selected"]
    r4(S).to_csv(O / "selection_rule.csv", index=False)
    Sg = pd.read_csv(P / "models/candidates_subgroups_fold3.csv")
    Sg = Sg[Sg.candidate.isin(["C0_ENS21_recipe_global_weight", "C4a_volume_group_scaling"])]
    for by in ("volume_tercile", "hgroup", "category_id", "zero_band"):
        t = Sg[Sg.by == by].groupby(["group", "candidate"])[["WAPE", "Bias", "RMSE"]].mean().unstack()
        t.columns = [f"{a} {'C0' if b.startswith('C0') else 'C4a'}" for a, b in t.columns]
        r4(t.reset_index()).to_csv(O / f"subgroup_{by}.csv", index=False)
    stg = Sg[Sg.by == "store_id"].groupby(["group", "candidate"]).WAPE.mean().unstack()
    pd.DataFrame([{"stores": len(stg), "stores_improved_by_C4a": int((stg.iloc[:, 1] < stg.iloc[:, 0]).sum())}]).to_csv(O / "subgroup_store_count.csv", index=False)
    A = pd.read_csv(P / "models/aggregate_side_effects_fold3.csv")
    A.columns = ["candidate", "store weekly WAPE", "category weekly WAPE", "chain weekly WAPE"]
    r4(A).to_csv(O / "aggregate_side_effects.csv", index=False)
    pd.read_csv(P / "checks.csv").to_csv(O / "checks.csv", index=False)
    print("ok")


if __name__ == "__main__":
    main()
