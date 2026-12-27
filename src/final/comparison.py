"""Consolidated comparison and per-level rankings (from saved result tables only). Run: python -m src.final.comparison"""
import pandas as pd

from src.final.model_tables import I, T, NAME
from src.models import common as cm


def best(df, level, evidence):
    out = {"level": level, "evidence": evidence, "models_compared": len(df)}
    for m in ("WAPE", "MAE", "RMSE"):
        r = df.loc[df[m].idxmin()]
        out[f"best_{m}"] = f"{r.model_id} ({r[m]:.4f})"
    r = df.loc[df.Bias.abs().idxmin()]
    out["lowest_abs_Bias"] = f"{r.model_id} ({r.Bias:+.4f})"
    return out


def main():
    V = pd.read_csv(T / "validation_fold3_metrics.csv")
    rank = [best(V, "store x category weekly", "fold-3 validation (common rows)")]
    Vr = V[["model_id", "model", "WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias"]].copy()
    for m in ("WAPE", "MAE", "RMSE"):
        Vr[f"rank_{m}"] = Vr[m].rank(method="min").astype(int)
    Vr["rank_absBias"] = Vr.Bias.abs().rank(method="min").astype(int)
    Vr.sort_values("WAPE").to_csv(T / "ranking_store_category_weekly_validation.csv", index=False)
    ML = pd.read_csv(T / "test_multilevel_previously_reused.csv")
    lv = ["store x category, week", "store, week", "category, week", "chain, week", "store x category, 4-week", "store, 4-week",
          "category, 4-week", "chain, 4-week"]
    allr = []
    for l in lv:
        d = ML[ML.level == l].copy()
        rank.append(best(d, l, "test set B (previously reused)"))
        for m in ("WAPE", "MAE", "RMSE"):
            d[f"rank_{m}"] = d[m].rank(method="min").astype(int)
        d["rank_absBias"] = d.Bias.abs().rank(method="min").astype(int)
        allr.append(d)
    pd.concat(allr).assign(model=lambda x: x.model_id.map(NAME))[["level", "model_id", "model", "WAPE", "MAE", "RMSE", "Bias", "rank_WAPE",
        "rank_MAE", "rank_RMSE", "rank_absBias"]].to_csv(T / "ranking_multilevel_testB_previously_reused.csv", index=False)
    R = pd.DataFrame(rank)
    R["objective_choice"] = ["C4a (selected for store x category weekly WAPE; fold-3 0.4028 with parameters from folds 1-2)"] + \
        ["ENS21 or M2-L1 (unbiased forecasts summed bottom-up); C4a not recommended for aggregation"] * (len(R) - 1)
    R.to_csv(T / "best_model_per_level.csv", index=False)
    P23 = pd.read_csv(cm.ROOT / "outputs/p23/validation_comparison_final.csv")
    P23.to_csv(T / "phase23_foldwise_store_category.csv", index=False)
    A = pd.read_csv(cm.ROOT / "outputs/p22/models/aggregate_side_effects_fold3.csv")
    A.to_csv(T / "c4a_aggregate_side_effects_validation.csv", index=False)
    print(R.to_string())


if __name__ == "__main__":
    main()
