"""Phase 19 (D31) reporting tables and figure, built only from the saved P19 outputs (no training, no re-scoring).
Run: python -m src.p19_tables  -> outputs/p19/{validation_selection,ensemble_weights,test_summary_report,
                                    ensemble_inference_summary}.csv, outputs/figures/p19_validation_vs_test.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.utils.config import ROOT

P = ROOT / "outputs/p19"


def main():
    sel = json.load(open(P / "selection.json"))
    rows = []
    for m in ("M3", "M6"):
        for lr, w in sel[m]["candidates_val_wape"].items():
            rows.append({"model": m, "setting": f"learning rate {float(lr):g}" + (" (E1 setting)" if float(lr) == 1e-3 else ""),
                         "fold3_validation_WAPE": w, "selected": float(lr) == float(sel[m]["selected_lr"])})
    G = pd.read_csv(P / "m2_grid_validation.csv")
    for r in G.itertuples():
        rows.append({"model": "M2", "setting": f"lr {r.learning_rate}, leaves {r.num_leaves}, min_data {r.min_data_in_leaf}"
                     + (" (E1 setting)" if r.existing_E1_config else ""), "fold3_validation_WAPE": r.val_wape,
                     "selected": r.config == sel["M2"]["selected"]})
    V = pd.DataFrame(rows)
    V.to_csv(P / "validation_selection.csv", index=False)

    E = pd.read_csv(P / "ensemble_validation.csv")
    W = pd.DataFrame({"seed": E.seed,
                      "weights (M4, M3, M2)": E.weights_M4_M3_M2.str.replace("np.float64", "").str.replace("(", "", regex=False)
                      .str.replace(")", "", regex=False).map(lambda s: "(" + s.replace(", ", ", ").strip() + ")"),
                      "val WAPE ensemble (in-sample)": E.val_wape_ens_in_sample, "val WAPE M4": E.val_wape_M4,
                      "val WAPE M3": E.val_wape_M3, "val WAPE M2": E.val_wape_M2,
                      "split-half: ensemble": E.ens_fit_first_half_scored_second,
                      "split-half: best single": E[["M4_second_half", "M3_second_half", "M2_second_half"]].min(1),
                      "split-half improves": E.split_half_improves_over_best_single})
    W.to_csv(P / "ensemble_weights.csv", index=False)

    S = pd.read_csv(P / "test_summary.csv")
    S = S.rename(columns={"label": "model", "MAPE_pos": "MAPE (y>0)", "MAPE_excluded_zero_share": "zero share excl. from MAPE"})
    S.assign(WAPE_sd=S.WAPE_sd.round(4).astype(object).where(S.WAPE_sd.notna(), "— (deterministic, 1 run)")).to_csv(
        P / "test_summary_report.csv", index=False)

    R = pd.read_csv(P / "ensemble_inference.csv")

    def final(g):
        if g.favoured.nunique() > 1 or (g.grade_this_seed == "C").any():
            return "C"
        return "A" if (g.grade_this_seed == "A").all() else "B"
    out = []
    for b, g in R.groupby("B", sort=False):
        out.append({"ensemble vs": b, "dWAPE seed 42": g.delta.iloc[0], "dWAPE seed 123": g.delta.iloc[1],
                    "dWAPE seed 2025": g.delta.iloc[2], "grades by seed": "/".join(g.grade_this_seed),
                    "favoured": g.favoured.iloc[0] if g.favoured.nunique() == 1 else "mixed", "final grade": final(g)})
    I = pd.DataFrame(out)
    I.to_csv(P / "ensemble_inference_summary.csv", index=False)

    # figure: validation vs test WAPE for the E1 and P19 versions of M2, M3 and the ensemble vs M4
    T = S.set_index("model").WAPE
    pairs = [("M3", "M3 (E1 original)", "M3 (P19 tuned)"), ("M2", "M2 (E1 original)", "M2 (P19 tuned)"),
             ("M4 vs ENS", "M4 (E1 original)", "ENS_M4_M3_M2 (P19 tuned)")]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = range(len(pairs))
    ax.bar([i - 0.18 for i in x], [T[a] for _, a, _ in pairs], 0.36, label="E1 original / M4", color="#9aa9bf")
    ax.bar([i + 0.18 for i in x], [T[b] for _, _, b in pairs], 0.36, label="P19 tuned / ensemble", color="#2e5c8a")
    for i, (_, a, b) in enumerate(pairs):
        ax.text(i - 0.18, T[a] + 0.0005, f"{T[a]:.4f}", ha="center", fontsize=8)
        ax.text(i + 0.18, T[b] + 0.0005, f"{T[b]:.4f}", ha="center", fontsize=8)
    ax.set_xticks(list(x)); ax.set_xticklabels([p[0] for p in pairs])
    ax.set_ylim(0.41, 0.435); ax.set_ylabel("Test WAPE (set B, mean of seeds)")
    ax.set_title("Phase 19: test WAPE before and after validation-only tuning")
    ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(ROOT / "outputs/figures/p19_test_wape.png", dpi=160)
    print(V.round(4).to_string(), W.round(4).to_string(), S.round(4).to_string(), I.round(4).to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
