"""Assembles the final thesis from the approved thesis text (read-only) + the final-integration chapters.
Run: python -m src.final.thesis -> integration_final/FMCG_Sales_Forecasting_Final_Thesis.pdf"""
from src.final.pdf import make
from src.make_report_pdf import compute_values
from src.models import common as cm

TITLE = """# FMCG Sales Forecasting Using an Advanced Hybrid Decomposition, Deep Learning and Machine Learning Approach

**Final Thesis — M.Tech in Artificial Intelligence and Data Science**

**Submitted by:** Manthan Kewlani  ·  **Date:** November 2026

**Data:** the provided FMCG transactional dataset (origin unverified): 140 stores, 10 categories, 200 products, 156 weeks (2023-02-26 to 2026-02-15).

**Base paper:** Ma, Y.; He, L.; Zheng, J. (2025). STL-DCSInformer-ETS: A Hybrid Model for Medium- and Long-Term Sales Forecasting of Fast-Moving Consumer Goods. *Applied Sciences* 15, 1516.

**About this document:**
- It integrates Phases 1–23.
- Chapters 1–15 reproduce the approved Phase 17 thesis text, including the Phase 19 chapter. Chapters 16–26 and the appendices were added in the final integration.
- All numbers are read from executed project outputs. The methodology v5 is frozen, and all deviations D12–D35 are logged.
- **Evidence types are kept apart:**
  - validation results (folds 1–3);
  - previously reused test results (test set B, scored in Phases 15–21);
  - unscored forecasts;
  - independent test evidence, of which none exists yet for the final configuration.
- 100 − WAPE appears only as a labelled descriptive score; it is not accuracy.

[[pagebreak]]

[[toc]]

# Abstract

This thesis forecasts weekly unit sales of 1,400 store × category series (140 stores × 10 categories) of a provided FMCG dataset, 1–12 weeks ahead. Seven models are compared under one leakage-safe frame: seasonal naive (M1), LightGBM (M2), an LSTM encoder–decoder (M3), PatchTST (M4), a leakage-safe reimplementation of the base paper's STL-DCSInformer-ETS (M5), the proposed MSTL-TFT-ETS (M6) and M6 with LightGBM residual correction (M7).

A pre-registered seasonality test found no eligible seasonal period, so M6 ran as a Temporal Fusion Transformer. On test set B, PatchTST was best (WAPE {{wape_M4}}). The proposed M6 ({{wape_M6}}) was significantly better than the base-paper model ({{wape_M5}}), which was worse than the seasonal naive ({{wape_M1}}).

Five further phases (19–23, deviations D31–D35) improved the forecasts with validation-only decisions. They brought tuned learning rates, a multi-level evaluation, a median-loss LightGBM (test WAPE 0.4314 → 0.4188), and the ensemble ENS21 of PatchTST and LightGBM-median (test WAPE 0.4176). Hierarchical reconciliation was rejected after a covariance-leakage flaw was found and corrected. An error diagnosis showed that the remaining error is spread in proportion to volume and does not persist over time.

The configuration finally selected for the store × category weekly WAPE objective is C4a: LightGBM-median combined with a small, chronologically fitted PatchTST weight, then rescaled by volume tercile. Its fold-3 validation WAPE is 0.4028 and its pooled WAPE over folds 2–3 is 0.3985 (descriptive 100 − WAPE score 60.15, not accuracy). Its cost is under-forecasting of small series (bias −0.04), so ENS21 remains the recommended unbiased forecast for aggregated planning. At category and chain level, forecast WAPE is about 0.02–0.04. Test weeks were reused in Phases 15–21, so C4a's test-period forecasts are kept unscored for future, untouched data.

[[pagebreak]]
"""


def main():
    base = open(cm.ROOT / "reports/thesis_text.md").read()
    i1 = base.index("# 1. Introduction")
    iv = base.index("# Viva guide")
    body = base[i1:iv]
    tail = base[iv:]
    new = open(cm.ROOT / "integration_final/docs/thesis_final_chapters.md").read()
    out = TITLE + body + new + "\n[[pagebreak]]\n\n" + tail
    p = cm.ROOT / "integration_final/docs/FMCG_Sales_Forecasting_Final_Thesis.md"
    open(p, "w").write(out)
    print(make("integration_final/docs/FMCG_Sales_Forecasting_Final_Thesis.md",
               "integration_final/FMCG_Sales_Forecasting_Final_Thesis.pdf", compute_values()))


if __name__ == "__main__":
    main()
