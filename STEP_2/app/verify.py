"""4_verify.bat: dependencies, important files, saved models (loaded), outputs, checksums, dashboard and unit tests.
Read-only for all project results (pytest cache disabled; nothing is retrained or re-scored)."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HOME = Path(os.environ.get("FMCG_HOME", Path(__file__).resolve().parents[1]))
os.chdir(HOME); sys.path.insert(0, str(HOME))
RES = []


def check(name, fn):
    t = time.time()
    try:
        r = fn(); RES.append((name, "PASS", str(r or "")))
    except Exception as e:
        RES.append((name, "FAIL", f"{type(e).__name__}: {e}"))
    print(f"[{RES[-1][1]}] {name} {('- ' + RES[-1][2]) if RES[-1][2] else ''} ({time.time() - t:.1f}s)", flush=True)


def setup():
    r = subprocess.run([sys.executable, str(HOME / "app/setup_check.py")])
    assert r.returncode == 0, "setup_check failed"


def models():
    import lightgbm as lgb
    import torch
    b = lgb.Booster(model_file=str(HOME / "models/M2_store_category_P21_L1/model.txt"))
    n = 0
    for p in sorted((HOME / "models").rglob("*.pt")):
        torch.load(p, map_location="cpu", weights_only=False); n += 1
    txt = list((HOME / "models").rglob("model.txt"))
    for p in txt:
        lgb.Booster(model_file=str(p))
    return f"LightGBM-median {b.num_trees()} trees; {n} PyTorch weight files and {len(txt)} LightGBM models load"


def outputs():
    import pandas as pd
    from src.models import common as cm
    n = 0
    for v in ("E1", "P19", "P21", "P22_frozen_unscored"):
        for f in sorted((HOME / "outputs/forecasts/store_category" / v).glob("*.parquet")):
            F = pd.read_parquet(f); assert cm.check_complete(F, 1400) and F.yhat.notna().all(), f; n += 1
    vf = list((HOME / "integration_final/Individual_Model_Outputs/validation_forecasts_fold3").glob("*.csv"))
    assert len(vf) == 15
    return f"{n} test-period forecast files complete; 15 validation forecast files; selection {json.load(open(HOME / 'outputs/p23/selection_p23.json'))['selected']}"


def notebooks():
    import nbformat as nbf
    nbs = list((HOME / "notebooks").rglob("*.ipynb")) + [HOME / "integration_final/FMCG_Sales_Forecasting_Final_Notebook.ipynb"]
    bad = [p.name for p in nbs if any(o.get("output_type") == "error" for c in nbf.read(p, 4).cells if c.cell_type == "code" for o in c.get("outputs", []))]
    assert not bad, bad
    return f"{len(nbs)} notebooks open, no stored error outputs"


def package_manifest():
    r = subprocess.run("sha256sum -c --quiet CHECKSUMS.sha256", shell=True, capture_output=True, text=True)
    failed = [l for l in (r.stdout + r.stderr).splitlines() if "FAILED" in l]
    n = sum(1 for _ in open(HOME / "CHECKSUMS.sha256", encoding="utf-8"))
    assert r.returncode == 0, failed[:10]
    return f"all {n:,} delivered project files are byte-identical to the build (CHECKSUMS.sha256)"


def dashboard():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(HOME / "app/fmcg_dashboard.py"), default_timeout=300).run()
    pages = at.sidebar.radio[0].options
    for p in pages:
        at.sidebar.radio[0].set_value(p).run()
        assert not at.exception, (p, at.exception[0].value[:200])
    return f"{len(pages)} dashboard pages render without errors"


def tests():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or ["?"])[-1]
    assert r.returncode == 0, last
    return last


for n, f in (("Setup checks (libraries, PyTorch, LightGBM, checksums, smoke test)", setup), ("Saved trained models load", models),
             ("Saved forecasts and outputs", outputs), ("Notebooks", notebooks), ("Package file manifest", package_manifest),
             ("Dashboard (7 pages)", dashboard), ("Unit tests", tests)):
    check(n, f)
ok = all(s == "PASS" for _, s, _ in RES)
(HOME / "verify_report.txt").write_text("\n".join(f"{s}\t{n}\t{d}" for n, s, d in RES), encoding="utf-8")
print("\nRESULT:", "ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED (see above and verify_report.txt)")
sys.exit(0 if ok else 1)
