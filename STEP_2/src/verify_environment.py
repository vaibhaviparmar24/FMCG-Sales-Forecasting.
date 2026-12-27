"""Phase 4 - Step 3: verify the environment (no model training).

Checks, in order:
  1. Python version and hardware (CPU cores, RAM, disk, GPU).
  2. Every required library imports, and its version matches requirements.txt.
  3. The specific APIs the frozen methodology needs exist (STL, MSTL, ETSModel,
     Jeffreys beta quantile, LightGBM Tweedie objective, neuralforecast LSTM /
     PatchTST / TFT / MQLoss, SHAP TreeExplainer, notebook and PDF tools).
     APIs are inspected, not trained.
  4. Raw data files match their SHA-256 checksums (raw data untouched).
  5. The frozen methodology file matches its checksum.
  6. configs/config.yaml is internally consistent with the frozen calendar
     (80:20 split, dates, origin counts, folds, ramp-up, PatchTST patch count).
  7. The project folder structure exists.
Writes outputs/environment/environment_report.json and .md.

Run from the project root (inside the virtual environment):
    python src/verify_environment.py
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as md
import inspect
import json
import os
import platform
import shutil
import sys
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS: list[dict] = []


def check(section: str, name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append({"section": section, "check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {section} | {name} {('- ' + detail) if detail else ''}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- 1. Python + hardware
def check_system() -> dict:
    import psutil
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_cores_logical": os.cpu_count(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(psutil.virtual_memory().total / 1e9, 2),
        "ram_available_gb": round(psutil.virtual_memory().available / 1e9, 2),
        "disk_free_gb": round(shutil.disk_usage(ROOT).free / 1e9, 1),
    }
    check("system", "Python >= 3.10", sys.version_info >= (3, 10), info["python"])
    check("system", "CPU cores", (info["cpu_cores_logical"] or 0) >= 1, f"{info['cpu_cores_logical']} logical")
    check("system", "RAM", info["ram_total_gb"] > 4, f"{info['ram_total_gb']} GB total, {info['ram_available_gb']} GB free")
    check("system", "Disk space >= 5 GB free", info["disk_free_gb"] >= 5, f"{info['disk_free_gb']} GB free")
    import torch
    info["gpu_available"] = bool(torch.cuda.is_available())
    check("system", "Runs on CPU (GPU not required)", True, f"CUDA available: {info['gpu_available']} -> CPU used")
    return info


# ---------------------------------------------------------------- 2. libraries vs requirements.txt
def check_libraries() -> dict:
    pinned = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.strip()
        if line.startswith("# torch=="):
            pinned["torch"] = line.split("==")[1].split()[0]
        elif line and not line.startswith("#") and "==" in line:
            k, v = line.split("==")
            pinned[k] = v
    import_names = {"scikit-learn": "sklearn", "PyYAML": "yaml", "pytorch-lightning": "pytorch_lightning"}
    versions = {}
    for dist, want in pinned.items():
        try:
            importlib.import_module(import_names.get(dist, dist))
            have = md.version(dist)
            versions[dist] = have
            # torch reports a build tag (e.g. 2.15.0+cu132 / +cpu); compare the base version
            check("libraries", dist, have.split("+")[0] == want, f"installed {have}, pinned {want}")
        except Exception as e:  # noqa: BLE001
            check("libraries", dist, False, f"import failed: {e}")
    return versions


# ---------------------------------------------------------------- 3. APIs the methodology needs
def check_apis() -> None:
    from statsmodels.tsa.seasonal import STL, MSTL
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    sig = inspect.signature(ETSModel.__init__).parameters
    check("api", "statsmodels STL / MSTL available", callable(STL) and callable(MSTL))
    check("api", "statsmodels ETSModel(error, trend, seasonal) for ETS(A,A,M) and ETS(A,N,A)",
          all(k in sig for k in ("error", "trend", "seasonal", "seasonal_periods")))

    from scipy.stats import beta
    q = beta.ppf(0.975, 0 + 0.5, 100 + 0.5)   # Jeffreys upper bound, n = 0, N = 100
    check("api", "Jeffreys upper bound (scipy beta.ppf)", abs(q - 0.02475) < 1e-4, f"q_U(n=0, N=100) = {q:.5f}")

    import lightgbm as lgb
    # The compiled LightGBM library must contain the Tweedie objective and its parameter.
    lib = next(Path(lgb.__file__).parent.rglob("lib_lightgbm*"), None)
    has_tweedie = lib is not None and b"tweedie_variance_power" in lib.read_bytes()
    check("api", "LightGBM Tweedie objective compiled in", has_tweedie, f"lightgbm {lgb.__version__}, {lib.name if lib else 'lib not found'}")

    import neuralforecast.models as nfm
    from neuralforecast.losses.pytorch import MQLoss
    for name in ("LSTM", "PatchTST", "TFT"):
        check("api", f"neuralforecast.models.{name}", hasattr(nfm, name))
    tft_args = inspect.signature(nfm.TFT.__init__).parameters
    check("api", "TFT supports static / historical / future covariates",
          all(k in tft_args for k in ("stat_exog_list", "hist_exog_list", "futr_exog_list")))
    check("api", "Quantile loss (MQLoss) for P10/P50/P90", MQLoss is not None)

    import shap
    check("api", "SHAP TreeExplainer", hasattr(shap, "TreeExplainer"), f"shap {shap.__version__}")

    import torch
    torch.set_num_threads(2)
    check("api", "torch.set_num_threads(2)", torch.get_num_threads() == 2, f"threads = {torch.get_num_threads()}")
    for m in ("nbformat", "nbclient", "streamlit", "reportlab", "pyarrow"):
        importlib.import_module(m)
        check("api", f"{m} import", True)

    # PatchTST padding unit test (methodology V5-C4)
    from tests.test_patchtst_padding import test_patch_count_and_positions, test_neuralforecast_uses_same_padding
    try:
        test_patch_count_and_positions()
        test_neuralforecast_uses_same_padding()
        check("api", "PatchTST end padding -> 13 patches, positions as frozen (V5-C4)", True)
    except AssertionError as e:
        check("api", "PatchTST end padding -> 13 patches", False, str(e))


# ---------------------------------------------------------------- 4-5. checksums
def check_checksums() -> None:
    lines = (ROOT / "data" / "raw_checksums.sha256").read_text().split("\n")
    bad = []
    for line in filter(None, lines):
        digest, name = line.split()
        p = ROOT / "data" / "raw" / name
        if not p.exists() or sha256(p) != digest:
            bad.append(name)
    check("data", f"Raw files unchanged ({len(list(filter(None, lines)))} files, SHA-256)", not bad, ", ".join(bad))
    modes = {oct((p.stat().st_mode) & 0o777) for p in (ROOT / "data" / "raw").glob("*.csv")}
    check("data", "Raw files are read-only (mode 444)", modes == {"0o444"}, f"modes: {sorted(modes)}")
    want = (ROOT / "docs" / "Methodology_v5_FROZEN.sha256").read_text().split()[0]
    check("data", "Frozen methodology unchanged", sha256(ROOT / "docs" / "Methodology_v5_FROZEN.md") == want)


# ---------------------------------------------------------------- 6. config consistency
def check_config() -> None:
    from src.utils.config import load_config, week_start
    cfg = load_config()
    cal, fc = cfg["calendar"], cfg["forecast"]
    check("config", "Methodology checksum recorded in config",
          cfg["project"]["methodology_sha256"] == (ROOT / "docs" / "Methodology_v5_FROZEN.sha256").read_text().split()[0])
    n, tr, te = cal["n_weeks"], cal["train_weeks"], cal["test_weeks"]
    share = (tr[1] - tr[0] + 1) / n
    check("config", "80:20 chronological split", tr == [1, 125] and te == [126, 156] and tr[1] + 1 == te[0],
          f"train {tr[1]-tr[0]+1} weeks ({share:.1%}), test {te[1]-te[0]+1} weeks ({1-share:.1%})")
    dates = {"train_start": week_start(1, cfg), "train_end": week_start(125, cfg),
             "test_start": week_start(126, cfg), "test_end": week_start(156, cfg)}
    expect = {"train_start": "2023-02-26", "train_end": "2025-07-13", "test_start": "2025-07-20", "test_end": "2026-02-15"}
    check("config", "Split dates match frozen methodology",
          all(str(dates[k].date()) == v for k, v in expect.items()),
          ", ".join(f"{k}={dates[k].date()}" for k in dates))
    check("config", "Weeks start on Sunday", all(d.dayofweek == 6 for d in dates.values()))
    o, b = fc["origins_all"], fc["origins_balanced"]
    check("config", "Origin set O = 31, balanced set B = 20 origins",
          (o[1] - o[0] + 1, b[1] - b[0] + 1) == (31, 20) and b[1] + fc["horizon"] == te[1],
          f"O={o}, B={b}, last B target week {b[1] + fc['horizon']}")
    folds_ok = all(f["valid"][0] == f["train_end"] + 1 and f["valid"][1] - f["valid"][0] + 1 == 12
                   and f["valid"][1] <= tr[1] for f in cal["validation_folds"])
    check("config", "Validation folds inside training, 12 weeks each", folds_ok)
    ru = cal["ramp_up_weeks"]
    # The methodology quotes week START dates: week 45 starts Sun 2023-12-31; S1 starts at week 46 = 2024-01-07.
    check("config", "Ramp-up = weeks 1-45 (last ramp week starts 2023-12-31); S1 starts week 46 = 2024-01-07",
          ru == [1, 45] and str(week_start(45, cfg).date()) == "2023-12-31"
          and cal["s1_post_ramp_train_weeks"][0] == 46 and str(week_start(46, cfg).date()) == "2024-01-07")
    p = cfg["models"]["M4_patchtst"]
    L, P, S = cfg["models"]["context_length"], p["patch_len"], p["stride"]
    n_pad = ((L + S) - P) // S + 1
    check("config", "PatchTST patch count from config", n_pad == p["expected_patches"] == 13,
          f"no-pad {(L - P) // S + 1}, end-padded {n_pad}")


# ---------------------------------------------------------------- 7. folders
def check_folders() -> None:
    from src.setup_project_structure import FOLDERS
    missing = [f for f in FOLDERS if not (ROOT / f).is_dir()]
    check("folders", f"All {len(FOLDERS)} project folders exist", not missing, ", ".join(missing))


def main() -> None:
    print(f"Environment verification - {datetime.now():%Y-%m-%d %H:%M}\n")
    system = check_system()
    versions = check_libraries()
    check_apis()
    check_checksums()
    check_config()
    check_folders()
    n_fail = sum(r["status"] == "FAIL" for r in RESULTS)
    out = ROOT / "outputs" / "environment"
    out.mkdir(parents=True, exist_ok=True)
    report = {"timestamp": datetime.now().isoformat(timespec="seconds"), "system": system,
              "versions": versions, "checks": RESULTS, "passed": len(RESULTS) - n_fail, "failed": n_fail,
              "note": "No model was trained. APIs were inspected, not fitted."}
    (out / "environment_report.json").write_text(json.dumps(report, indent=2))
    md_lines = ["# Environment verification report", "",
                f"Run: {report['timestamp']} · Result: **{report['passed']} passed, {n_fail} failed** · No model trained.", "",
                "## System", "", "| Item | Value |", "|---|---|"] + \
               [f"| {k} | {v} |" for k, v in system.items()] + \
               ["", "## Checks", "", "| Section | Check | Status | Detail |", "|---|---|---|---|"] + \
               [f"| {r['section']} | {r['check']} | {r['status']} | {r['detail']} |" for r in RESULTS]
    (out / "environment_report.md").write_text("\n".join(md_lines) + "\n")
    print(f"\n{len(RESULTS) - n_fail} passed, {n_fail} failed -> outputs/environment/environment_report.md")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
