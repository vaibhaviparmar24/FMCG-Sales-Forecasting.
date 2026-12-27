"""Phase 21 report tables (from saved outputs only). Run: python -m src.p21_tables"""
import json

import pandas as pd

from src.utils.config import ROOT

P = ROOT / "outputs/p21"


def main():
    sel = json.load(open(P / "selection_p21.json"))
    G = pd.read_csv(P / "m2_l1_grid_validation.csv")
    t = sel["M2"]["val_wape_existing"]
    V = pd.DataFrame([{"model": "M2 E1 (Tweedie, lr 0.05, 63 leaves)", "fold3_validation_WAPE": t["M2 E1 (Tweedie)"]},
                      {"model": "M2 P19 (Tweedie, lr 0.02, 31 leaves)", "fold3_validation_WAPE": t["M2 P19 (Tweedie, tuned)"]}]
                     + [{"model": f"M2 L1: {r.config.replace('l1_', '')}" + (" (selected)" if r.config == sel["M2"]["L1_selected_config"] else ""),
                         "fold3_validation_WAPE": r.val_wape} for r in G.itertuples()])
    V.to_csv(P / "report_validation_m2.csv", index=False)
    E = pd.read_csv(P / "ensemble21_validation.csv")
    pd.DataFrame({"seed": E.seed, "weights (M4, M3, M2-L1)": E.weights_M4_M3_M2,
                  "val ENS21 (in-sample)": E.val_wape_ens_in_sample, "val M4": E.val_wape_M4, "val M2-L1": E.val_wape_M2,
                  "split-half ENS21 (119-124)": E.ens_fit_113_118_scored_119_124,
                  "split-half best single": E[["M4_119_124", "M3_119_124", "M2_119_124"]].min(axis=1),
                  "split-half improves": E.H2_split_half_beats_best_single}).to_csv(P / "report_validation_ensemble.csv", index=False)
    R = pd.read_csv(P / "reconciliation_validation.csv")
    R2 = R[["base", "shrinkage_lambda", "bottom_wape_119_124_unreconciled", "bottom_wape_119_124_OLS", "bottom_wape_119_124_WLS_struct",
            "bottom_wape_119_124_WLS_var", "bottom_wape_119_124_MinT_shrink"]]
    R2.columns = ["base", "lambda", "unreconciled", "OLS", "WLS struct", "WLS var", "MinT shrink"]
    R2.to_csv(P / "report_validation_reconciliation.csv", index=False)
    R3 = R[["base", "upper_ETS_wape_chain", "upper_bottomup_wape_chain", "upper_ETS_wape_cat", "upper_bottomup_wape_cat",
            "upper_ETS_wape_store", "upper_bottomup_wape_store"]]
    R3.columns = ["base", "chain ETS", "chain bottom-up", "category ETS", "category bottom-up", "store ETS", "store bottom-up"]
    R3.to_csv(P / "report_validation_upper.csv", index=False)
    S = pd.read_csv(P / "test_summary.csv")
    S = S.rename(columns={"label": "model", "MAPE_pos": "MAPE (y>0)", "descriptive_score_100_minus_WAPE": "100-WAPE (descriptive)"})
    S["WAPE_sd"] = S.WAPE_sd.round(4).astype(object).where(S.WAPE_sd.notna(), "— (1 run)")
    S[["model", "WAPE", "MAE", "RMSE", "MASE", "MAPE (y>0)", "Bias", "WAPE_sd", "n_seeds", "100-WAPE (descriptive)"]].to_csv(P / "report_test_summary.csv", index=False)
    I = pd.read_csv(P / "test_inference.csv")
    I[["comparison", "seed_A", "WAPE_A", "WAPE_B", "delta", "ci_lo", "ci_hi", "p_boot_holm", "p_2way_holm", "grade_this_seed",
       "favoured"]].to_csv(P / "report_test_inference.csv", index=False)
    M = pd.read_csv(P / "test_multilevel_summary.csv")
    lv = ["store x category, week", "store, week", "category, week", "chain, week", "store x category, 4-week", "category, 4-week"]
    W = M.pivot(index="label", columns="level", values="WAPE")[lv].sort_values(lv[0]).round(4)
    W.columns = [c.replace(" x ", "×").replace(", ", " ") for c in W.columns]
    W = W.reset_index()
    W.to_csv(P / "report_test_multilevel_wape.csv", index=False)
    print("ok")


if __name__ == "__main__":
    main()
