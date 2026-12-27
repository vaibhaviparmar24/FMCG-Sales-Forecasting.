"""Phase 23 report tables (saved outputs only). Run: python -m src.p23.tables"""
import pandas as pd

from src.p23.experiments import P

O = P / "report"
O.mkdir(exist_ok=True)
NICE = {"REF_ENS21_frozen_weights (look-ahead/in-sample)": "ENS21 frozen weights (info only)", "REF_ENS21_recipe": "ENS21 recipe",
        "REF_LightGBM_median_alone": "LightGBM-median alone", "REF_C4a": "C4a (Phase 22)"}


def main():
    F = pd.read_csv(P / "validation_comparison_foldwise.csv")
    PO = pd.read_csv(P / "validation_comparison_overall_folds2_3.csv").assign(fold="overall (2+3)")
    A = pd.concat([F, PO], ignore_index=True)
    A["model"] = A.candidate.map(NICE).fillna(A.candidate)
    A[["model", "fold", "WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias", "Bias_low_tercile"]].round(5).to_csv(
        P / "validation_comparison_final.csv", index=False)
    W = A.pivot_table(index="model", columns="fold", values="WAPE", aggfunc="first")
    W.columns = [f"fold {c}" if str(c)[0].isdigit() else str(c) for c in W.columns]
    W.sort_values("fold 3").round(5).astype(object).where(W.sort_values("fold 3").notna(), "—").reset_index().to_csv(O / "wape_foldwise.csv", index=False)
    o = PO.assign(model=PO.candidate.map(NICE).fillna(PO.candidate))
    o[["model", "WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias", "Bias_low_tercile"]].sort_values("WAPE").round(5).to_csv(O / "overall.csv", index=False)
    f3 = A[A.fold.astype(str) == "3"]
    f3[["model", "WAPE", "MAE", "RMSE", "MASE", "MAPE_pos", "Bias", "Bias_low_tercile"]].sort_values("WAPE").round(5).to_csv(O / "fold3.csv", index=False)
    S = pd.read_csv(P / "selection_rule_check.csv")
    S.columns = ["candidate", "fold3 dWAPE", "fold2 dWAPE", "r1 size", "r2 fold2", "r3 seeds", "r4 CI", "r5 bias", "r6 RMSE",
                 "fold3 WAPE", "fold3 Bias", "fold3 RMSE", "qualifies"]
    S.round(5).to_csv(O / "selection_rule.csv", index=False)
    pd.read_csv(P / "low_volume_diagnosis.csv").round(4).to_csv(O / "low_volume.csv", index=False)
    s = pd.read_csv(P / "sensitivity_fixed_factor_sets.csv")
    t = s.groupby(["factor_set", "fold"])[["WAPE", "Bias"]].mean().unstack().round(5)
    t.columns = [f"{a} fold {b}" for a, b in t.columns]
    t.reset_index().to_csv(O / "sensitivity.csv", index=False)
    R = pd.read_csv(P / "validation_comparison_by_seed.csv")
    R[(R.fold == 3) & R.candidate.str.match("^[ABD]")][["candidate", "seed", "WAPE", "dWAPE_vs_C4a", "ci_lo", "ci_hi"]].round(5).to_csv(O / "by_seed_ci.csv", index=False)
    pd.read_csv(P / "checks.csv").to_csv(O / "checks.csv", index=False)
    print("ok")


if __name__ == "__main__":
    main()
