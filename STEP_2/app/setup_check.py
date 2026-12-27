"""1_setup.bat check (read-only for the project): Python, every pinned library, CPU smoke tests of PyTorch and
LightGBM, project files, approved checksums and a live recomputation of the selected model's validation WAPE.
Writes setup_report.txt and (on success) setup_ok.flag in the project root. Never retrains, never scores test weeks."""
import datetime as dt
import importlib
import importlib.metadata as md
import os
import platform
import sys
import time
import traceback
from pathlib import Path

HOME = Path(os.environ.get("FMCG_HOME", Path(__file__).resolve().parents[1]))
LOG, FAIL = [], []


def say(msg, ok=None):
    line = ("" if ok is None else ("[ OK ] " if ok else "[FAIL] ")) + msg
    print(line, flush=True); LOG.append(line)
    if ok is False:
        FAIL.append(msg)


def step(name, fn):
    t = time.time()
    try:
        r = fn()
        say(f"{name}{(' - ' + str(r)) if r else ''}  ({time.time() - t:.1f}s)", True)
    except Exception as e:
        say(f"{name}: {type(e).__name__}: {e}", False)
        LOG.append(traceback.format_exc())


def python_ok():
    assert sys.version_info[:2] == (3, 13), sys.version
    assert platform.architecture()[0] == "64bit"
    exe = Path(sys.executable).resolve()
    kind = "bundled" if exe.parent == (HOME / "python").resolve() else (".venv" if ".venv" in exe.parts else "OTHER")
    assert kind != "OTHER", f"unexpected Python: {exe}"
    return f"Python {platform.python_version()} ({kind}: {exe})"


def pinned_ok():
    req = [l.split("==") for l in (HOME / "requirements-windows.txt").read_text().splitlines() if "==" in l and not l.startswith("#")]
    bad = []
    for name, ver in req:
        try:
            got = md.version(name)
            if got != ver.strip():
                bad.append(f"{name} {got}!={ver}")
        except md.PackageNotFoundError:
            bad.append(f"{name} missing")
    assert not bad, "; ".join(bad[:10])
    return f"{len(req)} pinned packages at the exact versions"


def imports_ok():
    mods = ["numpy", "pandas", "scipy", "sklearn", "statsmodels", "lightgbm", "torch", "pyarrow", "matplotlib", "yaml", "psutil",
            "reportlab", "nbformat", "nbclient", "ipykernel", "notebook", "streamlit", "altair", "shap", "openpyxl", "pytest"]
    for m in mods:
        importlib.import_module(m)
    return f"{len(mods)} key libraries import"


def torch_ok():
    import torch
    torch.set_num_threads(2)
    y = torch.nn.TransformerEncoderLayer(52, 4, batch_first=True)(torch.randn(1, 32, 52))
    assert y.shape == (1, 32, 52)
    return f"PyTorch {torch.__version__} CPU forward pass, threads={torch.get_num_threads()}, CUDA used: no"


def lgb_ok():
    import lightgbm as lgb
    import numpy as np
    X = np.random.default_rng(0).normal(size=(500, 5)); y = X[:, 0] * 2 + 1
    lgb.train({"objective": "l1", "verbose": -1, "num_threads": 2}, lgb.Dataset(X, y), 20)
    return f"LightGBM {lgb.__version__} training smoke test"


def resources():
    import psutil
    ram = psutil.virtual_memory().total / 2 ** 30
    if ram < 6:
        say(f"only {ram:.1f} GB RAM - close other programs before running the notebook or dashboard")
    return f"{os.cpu_count()} logical CPUs, {ram:.1f} GB RAM, {psutil.disk_usage(str(HOME)).free / 2 ** 30:.1f} GB free disk, folder path length {len(str(HOME))}"


def project_ok():
    need = ["configs/config.yaml", "data/raw/ORDER.csv", "data/processed/panel_store_category.parquet", "outputs/forecasts/store_category/E1",
            "outputs/p23/selection_p23.json", "models/M2_store_category_P21_L1/model.txt", "models/M4_store_category_E1/final_seed42/final.pt",
            "app/fmcg_dashboard.py", "PowerBI_Data_Package/data/fact_forecast_validation_fold3.csv",
            "integration_final/FMCG_Sales_Forecasting_Final_Notebook.ipynb", "FINAL_SUBMISSION/FMCG_Sales_Forecasting_Final_Thesis.pdf", "src/models/deep.py"]
    miss = [n for n in need if not (HOME / n).exists()]
    assert not miss, f"missing: {miss}"
    return f"{len(need)} key project files present"


def checksums_ok():
    os.chdir(HOME); sys.path.insert(0, str(HOME))
    from src.models import common as cm
    return cm.verify_approved()


def smoke_ok():
    from src.p23 import experiments as p23
    J = p23.load(42)
    ev, out, _ = p23.candidates(J, 3)
    w = p23.wape(out["REF_C4a"], ev.y)
    assert abs(w - 0.402804091108158) < 1e-9, w
    return f"C4a fold-3 validation WAPE recomputed from saved forecasts = {w:.4f} (matches the frozen value)"


def main():
    say(f"FMCG setup check {dt.datetime.now():%Y-%m-%d %H:%M} on {platform.platform()}")
    for n, f in (("Python", python_ok), ("Pinned library versions", pinned_ok), ("Library imports", imports_ok), ("PyTorch (CPU)", torch_ok),
                 ("LightGBM", lgb_ok), ("Computer resources", resources), ("Project files", project_ok),
                 ("Approved checksums (Phase 5-8 results, methodology, 14 raw files)", checksums_ok), ("Saved-results smoke test", smoke_ok)):
        step(n, f)
    (HOME / "setup_report.txt").write_text("\n".join(LOG), encoding="utf-8")
    flag = HOME / "setup_ok.flag"
    if FAIL:
        flag.unlink(missing_ok=True)
        print(f"\n{len(FAIL)} check(s) failed."); return 1
    flag.write_text(f"setup verified {dt.datetime.now().isoformat(timespec='seconds')} with {sys.executable}\n", encoding="utf-8")
    print("\nAll setup checks passed."); return 0


if __name__ == "__main__":
    sys.exit(main())
