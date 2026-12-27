"""Phase 4 - Step 1: create the project folder structure.

What it does
------------
Creates every folder the project needs (safe to run many times: existing
folders and files are never touched or overwritten). Each folder gets a short
README.md explaining what belongs in it, so the structure documents itself.

How to run (from the project root):
    python src/setup_project_structure.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# folder -> one-line purpose (written to the folder's README.md if missing)
FOLDERS = {
    "data/raw": "Original CSV files exactly as provided. Read-only. Never edited. Checksums in data/raw_checksums.sha256.",
    "data/interim": "Intermediate tables (e.g. weekly aggregates, orders_missing_items.csv) produced by preprocessing.",
    "data/processed": "Final analytical datasets used by models (Parquet), with zero/missing class labels.",
    "data/features": "Leakage-safe feature tables by origin (Phase 6).",
    "data/decomposition_cache": "Cached causal (per-origin) STL/MSTL components and ETS states (LSSG, methodology 5.0).",
    "src": "Python source code (pipeline, analysis, models, evaluation).",
    "src/data": "Data loading, cleaning, weekly aggregation, zero/missing classification.",
    "src/features": "Feature engineering (groups A-G) and the leakage test.",
    "src/analysis": "Store-wise zero-sales monitoring and product root-cause analysis.",
    "src/models": "The seven models M1-M7 (one module each).",
    "src/evaluation": "Common evaluation frame, metrics, statistical inference, ablations.",
    "src/utils": "Shared helpers: config loading, logging, seeds, checkpoints.",
    "configs": "Frozen configuration (config.yaml) used by every script.",
    "notebooks": "The complete Jupyter notebook (final deliverable 2).",
    "models": "Saved model checkpoints and fitted objects.",
    "models/checkpoints": "Per-epoch training checkpoints (resumable training).",
    "outputs": "All generated results.",
    "outputs/audit": "Phase 2 dataset audit tables and figures.",
    "outputs/environment": "Phase 4 environment verification report.",
    "outputs/benchmark": "Measured compute costs (start of Phase 9, see deviations_log D12).",
    "outputs/preprocessing": "Phase 5 validation checks and class counts.",
    "outputs/features": "Phase 6 feature summaries and leakage-test results.",
    "outputs/store_analysis": "Phase 7 store zero-sales tables, alerts and charts.",
    "outputs/product_analysis": "Phase 8 product zero-sales and root-cause tables and charts.",
    "outputs/forecasts": "Long table of every scored forecast row (model, seed, series, origin, h, y, y_hat, ...).",
    "outputs/metrics": "Metric tables, model comparison, ablations, sensitivity runs.",
    "outputs/statistics": "Bootstrap, two-way cluster, DM and win-rate results.",
    "outputs/explainability": "SHAP and TFT variable-importance outputs.",
    "outputs/figures": "Final charts used in the notebook, dashboard and PDF.",
    "dashboard": "Streamlit dashboard (reads only from outputs/).",
    "reports": "Phase reports, deviations log.",
    "docs": "Frozen methodology, base paper, PDF guide sources.",
    "docs/base_paper": "Original base research paper (STL-DCSInformer-ETS).",
    "tests": "Unit tests (leakage test, PatchTST padding, metrics, zero rules).",
    "logs": "Run logs for every pipeline step.",
    "deliverables": "The three final files: project ZIP, notebook, PDF guide.",
}


def main() -> None:
    created = []
    for rel, purpose in FOLDERS.items():
        folder = ROOT / rel
        if not folder.exists():
            folder.mkdir(parents=True)
            created.append(rel)
        readme = folder / "README.md"
        # data/raw is read-only and must contain only the original files,
        # so its description lives in the project README instead.
        if rel != "data/raw" and not readme.exists():
            readme.write_text(f"# {rel}\n\n{purpose}\n")
    # src sub-packages need __init__.py so they can be imported
    for pkg in ["src", "src/data", "src/features", "src/analysis", "src/models",
                "src/evaluation", "src/utils", "tests"]:
        init = ROOT / pkg / "__init__.py"
        if not init.exists():
            init.write_text("")
    print(f"Project root: {ROOT}")
    print(f"Folders checked: {len(FOLDERS)}; newly created: {len(created)}")
    for c in created:
        print("  +", c)


if __name__ == "__main__":
    main()
