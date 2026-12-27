"""Phase 18 - final validation, checksum report and packaging.

1. Verify approved Phase 5-8 / methodology / raw checksums.
2. Final validation: unit tests, forecast completeness for every model / seed / experiment, every notebook executed
   without error outputs, required deliverables present.
3. SHA-256 manifest of all Phase 9-18 outputs (outputs/final_checksums_phase9_18.sha256).
4. ZIP of the complete project (without the virtual environment, caches and smoke-test folders), then re-open the
   ZIP, test every member's CRC and compare the member list with the files on disk.
Run: python -m src.package_project
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import zipfile
from pathlib import Path

import nbformat
import pandas as pd

from src.models import common as cm
from src.utils.config import ROOT

ZIP = ROOT / "deliverables" / "FMCG_Sales_Forecasting_Complete_Project.zip"
EXCLUDE_DIRS = {".venv", "__pycache__", ".ipynb_checkpoints", "smoke", ".pytest_cache"}
REQUIRED = ["deliverables/FMCG_Sales_Forecasting_Complete_Notebook.ipynb",
            "deliverables/FMCG_Sales_Forecasting_Thesis_and_Viva_Guide.pdf", "dashboard/app.py", "requirements.txt",
            "README.md", "README_ENVIRONMENT.md", "docs/Methodology_v5_FROZEN.md", "reports/deviations_log.md",
            "outputs/metrics/e1_summary.csv", "outputs/statistics/inference_e1.csv",
            "outputs/p19/selection.json", "outputs/p19/test_summary.csv", "reports/11_Phase19_Optimisation_Ensemble_Report.md",
            "deliverables/FMCG_Model_Summary_and_Error_Metrics.pdf"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def files_for_zip():
    out = []
    for d, dirs, fs in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in EXCLUDE_DIRS and not x.startswith("smoke_")]
        for f in fs:
            p = Path(d) / f
            if p == ZIP or p.suffix == ".pyc" or "smoke_runs" in f or f == "ckpt.pt":   # ckpt.pt = resumable optimizer state
                continue
            out.append(p)
    return sorted(out)


def validation():
    rows = []
    add = lambda c, ok, d="": rows.append({"check": c, "status": "PASS" if ok else "FAIL", "detail": d})
    add("approved Phase 5-8, methodology and raw checksums", True, cm.verify_approved())
    r = subprocess.run("python -m pytest -q tests", shell=True, cwd=ROOT, capture_output=True, text=True)
    add("unit tests (pytest)", r.returncode == 0, r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-200:])
    for lvl in ("store_category", "product"):
        for var in ("E1", "ablations", "S1", "S3", "P19"):
            for f in sorted((ROOT / "outputs/forecasts" / lvl / var).glob("*.parquet")):
                F = pd.read_parquet(f)
                n = int(F.sid.nunique())
                add(f"forecast complete: {lvl}/{var}/{f.name}", cm.check_complete(F, n) and (F.yhat >= 0).all(), f"{len(F)} rows, {n} series")
    for nb in sorted(list((ROOT / "notebooks").glob("*.ipynb")) + list((ROOT / "deliverables").glob("*.ipynb"))):
        x = nbformat.read(nb, 4)
        code = [c for c in x.cells if c.cell_type == "code"]
        err = sum(o.output_type == "error" for c in code for o in c.get("outputs", []))
        unexec = sum(c.execution_count is None for c in code)
        add(f"notebook executed without errors: {nb.relative_to(ROOT)}", err == 0 and unexec == 0, f"{len(code)} code cells, {err} errors, {unexec} unexecuted")
    for q in REQUIRED:
        add(f"deliverable present: {q}", (ROOT / q).exists())
    V = pd.DataFrame(rows)
    V.to_csv(cm.out("final_validation_report.csv"), index=False)
    return V


def manifest():
    keep = []
    for sub in ("outputs", "deliverables", "notebooks", "reports", "dashboard", "src", "tests", "scripts"):
        for p in sorted((ROOT / sub).rglob("*")):
            if p.is_file() and not any(x in p.parts for x in EXCLUDE_DIRS) and p != ZIP and "smoke" not in str(p) and p.suffix != ".pyc":
                keep.append(p)
    lines = [f"{sha(p)}  {p.relative_to(ROOT)}" for p in keep]
    (ROOT / "outputs/final_checksums_phase9_18.sha256").write_text("\n".join(lines) + "\n")
    return len(lines)


def make_zip():
    fs = files_for_zip()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in fs:
            z.write(p, Path("FMCG_Sales_Forecasting") / p.relative_to(ROOT))
    with zipfile.ZipFile(ZIP) as z:
        bad = z.testzip()
        names = set(z.namelist())
    expect = {str(Path("FMCG_Sales_Forecasting") / p.relative_to(ROOT)) for p in fs}
    rep = {"zip": str(ZIP), "size_MB": round(ZIP.stat().st_size / 1e6, 1), "members": len(names), "crc_failure": bad,
           "missing_members": sorted(expect - names)[:20], "extra_members": sorted(names - expect)[:20],
           "required_present": {q: f"FMCG_Sales_Forecasting/{q}" in names for q in REQUIRED},
           "sha256": sha(ZIP)}
    json.dump(rep, open(cm.out("zip_verification.json"), "w"), indent=1)
    return rep


if __name__ == "__main__":
    V = validation()
    print(V.status.value_counts().to_dict())
    print(V[V.status == "FAIL"].to_string())
    print("manifest files:", manifest())
    print(json.dumps(make_zip(), indent=1)[:1500])
    print(cm.verify_approved())
