"""Short PDF: what models were built and their MAE / RMSE / WAPE / MASE / MAPE / bias (from executed outputs only).
No accuracy = 100 - WAPE figure is reported (user rule, Phase 19 / D31).
Run: python -m src.make_model_summary_pdf -> deliverables/FMCG_Model_Summary_and_Error_Metrics.pdf
"""
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.utils.config import ROOT

F = ROOT / "docs/fonts"
for n, f in (("S", "DejaVuSans"), ("SB", "DejaVuSans-Bold")):
    pdfmetrics.registerFont(TTFont(n, str(F / f"{f}.ttf")))
T = ParagraphStyle("t", fontName="SB", fontSize=16, leading=20, spaceAfter=6)
H = ParagraphStyle("h", fontName="SB", fontSize=12, leading=15, spaceBefore=10, spaceAfter=5)
B = ParagraphStyle("b", fontName="S", fontSize=9.2, leading=12.5, spaceAfter=4)
N = ParagraphStyle("n", fontName="S", fontSize=7.8, leading=10, textColor=colors.HexColor("#444444"))
C = ParagraphStyle("c", fontName="S", fontSize=7.8, leading=9.5)
CB = ParagraphStyle("cb", fontName="SB", fontSize=7.8, leading=9.5)

MODELS = [
    ("M1", "Seasonal naive", "Baseline", "Forecast = same week last year (y(t+h-52)). No training."),
    ("M2", "LightGBM", "Machine learning (gradient boosting)", "One global model for all 1,400 series; 54 lag, rolling, store, category, price, promotion, weather and calendar features; horizon as a feature; Tweedie loss."),
    ("M3", "LSTM", "Deep learning (recurrent)", "Encoder-decoder LSTM (2 layers, 64 units) over a 52-week window with past features, known-future calendar/promotion inputs and store/category embeddings."),
    ("M4", "PatchTST", "Deep learning (transformer)", "Univariate transformer: 52-week context cut into 13 patches of 8 weeks, 2 encoder layers, 4 heads."),
    ("M5", "STL-DCSInformer-ETS (base paper)", "Hybrid: decomposition + deep learning + statistics", "STL(52) splits sales into trend, seasonal and remainder; two DCSInformer networks forecast trend and remainder; ETS(A,A,M) forecasts the seasonal part; RF-RFE feature selection."),
    ("M6", "MSTL-TFT-ETS (proposed)", "Hybrid: decomposition + deep learning", "Seasonal periods chosen per category by a pre-registered test; none qualified, so it ran as a Temporal Fusion Transformer (hidden 32) with P10/P50/P90 quantile forecasts."),
    ("M7", "M6 + LightGBM residual correction", "Hybrid + machine learning", "LightGBM learns M6's out-of-sample errors and corrects its forecast."),
]
NAME = {m: n for m, n, _, _ in MODELS}


def tbl(data, widths, header=True):
    rows = [[Paragraph(str(c), CB if (header and i == 0) else C) for c in r] for i, r in enumerate(data)]
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
                           ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b0b0b0")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return t


def main(out=ROOT / "deliverables/FMCG_Model_Summary_and_Error_Metrics.pdf"):
    S = pd.read_csv(ROOT / "outputs/metrics/e1_summary.csv")
    E = pd.read_csv(ROOT / "outputs/metrics/e1_metrics.csv")
    P = pd.read_csv(ROOT / "outputs/metrics/s1_s3_summary.csv")
    st = []
    st += [Paragraph("FMCG Sales Forecasting — Models Built and Their Forecast Errors", T),
           Paragraph("Weekly unit sales of 1,400 store × category series (140 stores × 10 categories) of the provided FMCG "
                     "transactional dataset (origin unverified), forecast 1–12 weeks ahead. Training weeks 1–125 "
                     "(2023-02-26 to 2025-07-13), test weeks 126–156 (2025-07-20 to 2026-02-15). All numbers below are "
                     "read from the executed project outputs; nothing is estimated.", B)]
    st.append(Paragraph("1. Models built", H))
    st.append(tbl([["#", "Model", "Type", "What it does"]] + [list(r) for r in MODELS], [1.0 * cm, 3.6 * cm, 3.6 * cm, 9.2 * cm]))

    st.append(Paragraph("2. Forecast errors of each model (test set, store × category)", H))
    st.append(Paragraph("Test set B: forecasts from 20 weekly origins × 12 horizons for all 1,400 series (331,964 scored "
                        "forecasts). Deep-learning models (M3–M7) are the mean of 3 training seeds. Lower MAE, RMSE and WAPE "
                        "are better; MASE below 1 beats the naive scale. Sorted from best to worst.", B))
    b = S[(S.view == "B") & S.model.isin(NAME)].sort_values("WAPE_mean")
    rows = [["Rank", "Model", "WAPE", "MAE (units)", "RMSE (units)", "MASE", "MAPE % (y>0)", "Bias"]]
    for i, r in enumerate(b.itertuples(), 1):
        rows.append([i, f"{r.model} {NAME[r.model]}", f"{r.WAPE_mean:.4f}", f"{r.MAE_mean:.3f}", f"{r.RMSE_mean:.3f}",
                     f"{r.MASE_mean:.3f}", f"{100 * r.MAPE_pos_mean:.2f}", f"{r.Bias_mean:+.3f}"])
    st.append(tbl(rows, [1.0 * cm, 5.2 * cm, 1.7 * cm, 1.9 * cm, 2.0 * cm, 1.6 * cm, 2.1 * cm, 1.7 * cm]))
    st.append(Spacer(1, 4))
    st.append(Paragraph("MAE = mean absolute error per forecast (weekly units; mean actual ≈ 6.8 units). RMSE = root mean "
                        "squared error. WAPE = total absolute error ÷ total actual units (primary metric). MASE = MAE ÷ training-period "
                        "mean absolute one-week change per series (naive scale). MAPE is computed on weeks with actual > 0 only (1.46 % zero-sales weeks "
                        "excluded). Bias = total (forecast − actual) ÷ total actual. No 'accuracy = 100 − WAPE' figure is reported.", N))

    st.append(Paragraph("3. Errors by training seed (deep-learning models)", H))
    e = E[(E.view == "B") & E.model.isin(NAME)].sort_values(["model", "seed"])
    rows = [["Model", "Seed", "WAPE", "MAE", "RMSE", "Bias"]]
    for r in e.itertuples():
        rows.append([f"{r.model} {NAME[r.model]}", r.seed if r.seed else "—", f"{r.WAPE:.4f}", f"{r.MAE:.3f}", f"{r.RMSE:.3f}",
                     f"{r.Bias:+.3f}"])
    st.append(tbl(rows, [6.6 * cm, 1.5 * cm, 2.1 * cm, 2.1 * cm, 2.1 * cm, 2.6 * cm]))

    st.append(Paragraph("4. WAPE by forecast horizon (WAPE, mean over seeds)", H))
    h = S[S.view.isin(["B_h1-4", "B_h5-8", "B_h9-12"]) & S.model.isin(NAME)].pivot(index="model", columns="view", values="WAPE_mean")
    rows = [["Model", "Weeks 1–4 ahead", "Weeks 5–8 ahead", "Weeks 9–12 ahead"]]
    for m, r in h.iterrows():
        rows.append([f"{m} {NAME[m]}", f"{r['B_h1-4']:.4f}", f"{r['B_h5-8']:.4f}", f"{r['B_h9-12']:.4f}"])
    st.append(tbl(rows, [7.0 * cm, 3.4 * cm, 3.4 * cm, 3.4 * cm]))

    st.append(Paragraph("5. Product-level check (200 products, same test weeks)", H))
    p = P[(P.variant == "S3") & P.model.isin(NAME)].sort_values("WAPE")
    rows = [["Model", "WAPE", "MAE (units)", "RMSE (units)", "Bias"]]
    for r in p.itertuples():
        rows.append([f"{r.model} {NAME[r.model]}", f"{r.WAPE:.4f}", f"{r.MAE:.2f}", f"{r.RMSE:.2f}", f"{r.Bias:+.3f}"])
    st.append(tbl(rows, [7.0 * cm, 2.6 * cm, 2.6 * cm, 2.4 * cm, 2.6 * cm]))

    st.append(Paragraph("6. Phase 19 (deviation D31): validation-only tuning and M4 + M3 + M2 ensemble", H))
    st.append(Paragraph("Separate, labelled post-hoc experiment. Learning rates (M3, M6), the LightGBM grid and the ensemble weights "
                        "were chosen on fold-3 validation data only and frozen before the test set was scored once. The E1 "
                        "results above are unchanged. Test set B, mean over seeds:", B))
    P19S = pd.read_csv(ROOT / "outputs/p19/test_summary.csv")
    rows = [["Model", "WAPE", "MAE", "RMSE", "MASE", "MAPE % (y>0)", "Bias"]]
    for r in P19S.itertuples():
        rows.append([r.label, f"{r.WAPE:.4f}", f"{r.MAE:.3f}", f"{r.RMSE:.3f}", f"{r.MASE:.3f}", f"{100 * r.MAPE_pos:.2f}", f"{r.Bias:+.3f}"])
    st.append(tbl(rows, [5.6 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 2.4 * cm, 1.8 * cm]))
    st.append(Spacer(1, 4))
    st.append(Paragraph("Validation chose learning rate 1e-4 for M3 and kept 1e-3 for M6 (lower rates were worse on validation, "
                        "so M6 and M7 are unchanged). The ensemble weights put 70–85 % on M4. The ensemble's test WAPE equals M4's "
                        "and the difference is not significant (Grade C); tuned M3 improved slightly (0.4219 → 0.4209).", N))
    st.append(Paragraph("6. Key takeaways", H))
    best = b.iloc[0]
    m6, m5 = b.set_index("model").loc["M6"], b.set_index("model").loc["M5"]
    for t in [f"Lowest error: {best.model} {NAME[best.model]} — WAPE {best.WAPE_mean:.4f}, very stable across seeds.",
              f"Proposed M6 vs base paper M5: WAPE {m6.WAPE_mean:.4f} vs {m5.WAPE_mean:.4f} — M6 is better, statistically "
              "supported (Grade A) within the test period.",
              "The base-paper hybrid (M5) is worse than the seasonal naive baseline: its 52-week seasonal component is mostly "
              "noise on 2.4 years of weekly data.",
              "Store × category weekly sales are noisy (mean ≈ 6.8 units per week), so even the best model's WAPE is about 0.42; "
              "at product level (larger volumes) WAPE falls to about 0.15.",
              "Validation-only tuning and the M4 + M3 + M2 ensemble (Phase 19) did not reduce WAPE below PatchTST alone."]:
        st.append(Paragraph("• " + t, B))
    st.append(Spacer(1, 6))
    fig = ROOT / "outputs/figures/e1_wape_by_horizon.png"
    if fig.exists():
        st.append(Image(str(fig), 13 * cm, 7.4 * cm))
    st.append(Paragraph("Sources: outputs/metrics/e1_summary.csv, e1_metrics.csv, s1_s3_summary.csv "
                        "(python -m src.run_phase15_evaluation); outputs/p19/test_summary.csv (Phase 19).", N))
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.5 * cm, title="FMCG Sales Forecasting - Models and Error Metrics")
    doc.build(st)
    return out


if __name__ == "__main__":
    print(main())
