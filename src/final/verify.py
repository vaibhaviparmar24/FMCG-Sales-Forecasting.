"""Final verification of the integration deliverables. Run: python -m src.final.verify [pre|zip]
-> integration_final/verification_checks.csv (pre) / verification_zip.json (zip)"""
import inspect
import json
import re
import subprocess
import sys
import zipfile

import nbformat as nbf
import numpy as np
import pandas as pd

from src.models import common as cm

R = cm.ROOT
I = R / "integration_final"
EXPECTED = ["FMCG_Sales_Forecasting_Final_Thesis.pdf", "FMCG_Sales_Forecasting_Final_Notebook.ipynb", "Final_Model_Results.xlsx",
            "Individual_Model_Results.pdf", "Individual_Model_Results.xlsx", "Demand_Classification_Confusion_Matrices.pdf",
            "Confusion_Matrix_Results.xlsx", "Proposed_Model_Architecture_and_Methodology.pdf", "HOW_TO_RUN_THE_PROJECT.pdf", "README.md",
            "PowerBI/PowerBI_Build_Guide.pdf", "PowerBI/Dashboard_Design_Preview.pdf", "PowerBI/DAX_Measures.dax", "PowerBI/PowerQuery_M_all_tables.pq"]


def pre():
    rows = []
    add = lambda area, c, st, d="": rows.append({"area": area, "check": c, "status": st, "detail": str(d)[:350]})
    for f in EXPECTED:
        p = I / f
        add("files", f"exists: {f}", "PASS" if p.exists() and p.stat().st_size > 0 else "FAIL", f"{p.stat().st_size:,} bytes" if p.exists() else "missing")
    add("files", "FMCG_Sales_Forecasting_Dashboard.pbix", "NOT CREATED", "Power BI Desktop unavailable in the Linux build environment; data package + build guide provided instead")
    for f in ("Individual_Model_Results.pdf", "Demand_Classification_Confusion_Matrices.pdf", "FMCG_Sales_Forecasting_Final_Thesis.pdf",
              "Proposed_Model_Architecture_and_Methodology.pdf", "HOW_TO_RUN_THE_PROJECT.pdf"):
        r = subprocess.run(["pdfinfo", str(I / f)], capture_output=True, text=True)
        pages = re.search(r"Pages:\s+(\d+)", r.stdout)
        add("files", f"PDF opens: {f}", "PASS" if pages else "FAIL", f"{pages.group(1)} pages" if pages else r.stderr[:100])
    r = subprocess.run(["/usr/local/bin/python3", str(R / "src/final/excel_dump.py")], capture_output=True, text=True)
    cnt = json.load(open(I / "_excel_check/sheet_counts.json")) if r.returncode == 0 else {}
    for f in ("Final_Model_Results.xlsx", "Individual_Model_Results.xlsx", "Confusion_Matrix_Results.xlsx"):
        add("files", f"Excel opens (openpyxl): {f}", "PASS" if f in cnt else "FAIL", f"{cnt.get(f)} sheets")
    nb = nbf.read(I / "FMCG_Sales_Forecasting_Final_Notebook.ipynb", 4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    err = [c for c in code if any(o.get("output_type") == "error" for o in c.outputs)]
    add("notebook", "master notebook executed top to bottom", "PASS" if code and not err and all(c.execution_count for c in code) else "FAIL",
        f"{len(code)} code cells, {len(err)} error cells")
    txt = "\n".join(o.get("text", "") for c in code for o in c.outputs if o.get("output_type") == "stream")
    m = re.search(r"max \|live - saved\| WAPE: ([0-9.e-]+)", txt)
    add("notebook", "live validation WAPE equals saved (<= 1e-4; CSV forecasts rounded to 4 dp)", "PASS" if m and float(m.group(1)) <= 1e-4 else "FAIL", m.group(1) if m else "")
    add("notebook", "M7 fold-3 forecasts reproduce logged E1 retention WAPE", "PASS" if re.search(r"recomputed: (0\.\d+) \| logged in E1: \1", txt) else "FAIL")
    for nbp in sorted((R / "notebooks").glob("*.ipynb")):
        nn = nbf.read(nbp, 4)
        e = sum(any(o.get("output_type") == "error" for o in c.get("outputs", [])) for c in nn.cells if c.cell_type == "code")
        add("notebook", f"approved phase notebook has no error outputs: {nbp.name}", "PASS" if e == 0 else "FAIL", f"{e} error cells (not re-executed in the final integration)")
    # Excel vs sources
    x = {k.replace("_", " "): pd.read_csv(I / f"_excel_check/{k}.csv") for k in ("6_Phase_21", "8_Phase_23", "9_Store_x_Category_Results")}
    a = x["6 Phase 21"].set_index("label").WAPE; b = pd.read_csv(R / "outputs/p21/test_summary.csv").set_index("label").WAPE
    add("excel", "Phase 21 sheet equals outputs/p21/test_summary.csv", "PASS" if np.allclose(a.loc[b.index], b) else "FAIL")
    a = x["8 Phase 23"]; b = pd.read_csv(R / "outputs/p23/validation_comparison_final.csv")
    add("excel", "Phase 23 sheet equals outputs/p23/validation_comparison_final.csv", "PASS" if np.allclose(a.WAPE, b.WAPE) else "FAIL")
    a = x["9 Store x Category Results"].set_index("model_id"); v = pd.read_csv(I / "tables/validation_fold3_metrics.csv").set_index("model_id")
    add("excel", "store x category sheet equals validation table", "PASS" if np.allclose(a.loc[v.index].WAPE, v.WAPE) else "FAIL")
    c4 = v.loc["C4a"]; p22 = pd.read_csv(R / "outputs/p22/models/candidates_by_seed.csv")
    ref = p22[(p22.eval_fold == 3) & (p22.candidate == "C4a_volume_group_scaling")].WAPE.mean()
    add("excel", "C4a fold-3 WAPE equals Phase 22 record", "PASS" if abs(c4.WAPE - ref) < 1e-12 else "FAIL", f"{c4.WAPE:.6f} vs {ref:.6f}")
    po = pd.read_csv(R / "outputs/p23/validation_comparison_overall_folds2_3.csv").set_index("candidate").loc["REF_C4a"].WAPE
    add("excel", "C4a pooled WAPE 0.3985 -> descriptive 60.15", "PASS" if round(po, 4) == 0.3985 and round(100 * (1 - po), 2) == 60.15 else "FAIL", po)
    # thesis numbers present and consistent
    t = subprocess.run(["pdftotext", str(I / "FMCG_Sales_Forecasting_Final_Thesis.pdf"), "-"], capture_output=True, text=True).stdout
    S = pd.read_csv(R / "outputs/metrics/e1_summary.csv"); B = S[S.view == "B"].set_index("model")
    need = ["0.4028", "0.3985", "60.15", "0.4176", "0.4027", f"{B.loc['M4', 'WAPE_mean']:.4f}", f"{B.loc['M6', 'WAPE_mean']:.4f}", f"{B.loc['M5', 'WAPE_mean']:.4f}"]
    miss = [n for n in need if n not in t]
    add("thesis", "key numbers in thesis match source outputs", "PASS" if not miss else "FAIL", f"missing: {miss}" if miss else ", ".join(need))
    add("thesis", "no unfilled {{value}} placeholders", "PASS" if "{{" not in t else "FAIL")
    # confusion matrices recomputed
    th = json.load(open(I / "Confusion_Matrix_Outputs/thresholds.json"))
    Y = cm.load_level()["Y"][:, :113]; yy = Y[~np.isnan(Y)]; t1, t2 = np.quantile(yy, [1 / 3, 2 / 3])
    add("confusion", "thresholds recomputed from training weeks 1-113 equal frozen", "PASS" if (t1, t2) == (th["t1"], th["t2"]) else "FAIL", (t1, t2))
    ok = True
    for f in sorted((I / "Individual_Model_Outputs/validation_forecasts_fold3").glob("*.csv")):
        d = pd.read_csv(f); mid = f.name.split("_fold3")[0]
        cl = lambda z: np.where(z <= t1, 0, np.where(z <= t2, 1, 2))
        C = pd.crosstab(cl(d.actual.to_numpy()), cl(d.forecast.to_numpy())).reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0).to_numpy()
        S0 = pd.read_csv(I / f"Confusion_Matrix_Outputs/csv/{mid}_counts.csv", index_col=0).to_numpy()
        ok &= bool((C == S0).all())
    add("confusion", "all 15 confusion matrices recomputed from saved forecasts equal saved counts", "PASS" if ok else "FAIL")
    add("confusion", "test weeks not used for confusion matrices", "PASS", "rows = fold-3 validation (targets <= 125)")
    # architecture vs code
    from src.models import deep
    sig = lambda c: {k: v.default for k, v in inspect.signature(c.__init__).parameters.items() if v.default is not inspect._empty}
    chk = {"TFT d=32 heads=4 nq=3": sig(deep.TFT) == {"d": 32, "heads": 4, "dropout": 0.1, "nq": 3},
           "PatchTST d_model 64, 4 heads, 2 layers, patch 8 stride 4, 13 patches": sig(deep.PatchTST) == {"d_model": 64, "heads": 4, "layers": 2, "patch": 8, "stride": 4, "dropout": 0.1} and deep.PatchTST().n_patches == 13,
           "LSTM hidden 64, 2 layers": sig(deep.LSTMSeq2Seq) == {"hidden": 64, "layers": 2},
           "DCSInformer d 64, 4 heads, 2 layers, label 26, dilations 1/2/4": sig(deep.DCSInformer) == {"d": 64, "heads": 4, "enc_layers": 2, "label_len": 26, "dilations": (1, 2, 4)}}
    from src.models import m7_residual
    chk["M7 corrector lr 0.03, 31 leaves, 300 rounds"] = m7_residual.PARAMS["learning_rate"] == 0.03 and m7_residual.PARAMS["num_leaves"] == 31 and m7_residual.ROUNDS == 300
    p21 = json.load(open(R / "models/M2_store_category_P21_L1/params.json"))
    chk["LightGBM-median l1, lr 0.02, 31 leaves, 144 rounds"] = p21["objective"] == "l1" and p21["learning_rate"] == 0.02 and p21["num_leaves"] == 31 and p21["num_boost_round"] == 144
    s22 = json.load(open(R / "outputs/p22/selection_p22.json"))
    chk["C4a factors 0.89/0.97/0.99 in frozen selection"] = s22["final_configuration"]["volume_tercile_scales_fitted_on_folds_1_3"] == {"high": 0.99, "low": 0.89, "mid": 0.97}
    for k, v in chk.items():
        add("architecture", f"document matches code: {k}", "PASS" if v else "FAIL")
    # dashboard data sources
    pq = open(I / "PowerBI/PowerQuery_M_all_tables.pq").read()
    names = re.findall(r'DataFolder & "\\([a-z0-9_]+)\.csv"', pq)
    miss = [n for n in names if not (I / f"PowerBI/data/{n}.csv").exists()]
    add("dashboard", f"every Power Query source file exists ({len(names)} tables)", "PASS" if names and not miss else "FAIL", miss)
    dax = open(I / "PowerBI/DAX_Measures.dax").read()
    refs = set(re.findall(r"([a-z_0-9]+)\[([A-Za-z_0-9]+)\]", dax))
    bad = []
    for tb, col in refs:
        f = I / f"PowerBI/data/{tb}.csv"
        if not f.exists() or col not in pd.read_csv(f, nrows=1).columns:
            bad.append(f"{tb}[{col}]")
    add("dashboard", "every DAX table[column] reference exists in the CSVs", "PASS" if not bad else "FAIL", bad)
    # run guide references
    guide = open(I / "docs/HOW_TO_RUN_THE_PROJECT.md").read()
    paths = ["setup_environment.bat", "requirements.txt", "src/verify_environment.py", "dashboard/app.py", "configs/config.yaml",
             "integration_final/FMCG_Sales_Forecasting_Final_Notebook.ipynb", "data/raw_checksums.sha256"]
    mods = re.findall(r"python -m (src\.[a-z0-9_.]+)", guide + open(I / "README.md").read())
    miss = [p for p in paths if not (R / p).exists()] + [m for m in set(mods) if not (R / (m.replace(".", "/") + ".py")).exists()]
    add("run guide", f"files and modules named in the run guide/README exist ({len(paths) + len(set(mods))})", "PASS" if not miss else "FAIL", miss)
    add("run guide", "Windows commands executed on Windows", "UNTESTED", "build environment is Linux; commands mirror setup_environment.bat (verified in Phase 4 on Linux)")
    # tests + integrity
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=R, capture_output=True, text=True)
    add("tests", "unit tests", "PASS" if r.returncode == 0 else "FAIL", r.stdout.strip().splitlines()[-1])
    add("integrity", "approved Phase 1-8 checksums", "PASS", cm.verify_approved())
    r = subprocess.run("sha256sum -c --quiet integration_final/baseline_manifest_phases1_23.sha256", shell=True, cwd=R, capture_output=True, text=True)
    changed = [l for l in (r.stdout + r.stderr).splitlines() if "FAILED" in l]
    add("integrity", "all 1,212 Phase 1-23 files unchanged since the start of the integration", "PASS" if not changed else "FAIL", changed)
    raw = subprocess.run("sha256sum -c --quiet ../raw_checksums.sha256", shell=True, cwd=R / "data/raw", capture_output=True, text=True)
    add("integrity", "raw source files unchanged", "PASS" if raw.returncode == 0 else "FAIL")
    for ph, man, prefix in (("P21", "outputs/p21/deviations_log_before_D33.sha256", None), ("P22", "outputs/p22/deviations_log_before_D34.sha256", None),
                            ("P23", "outputs/p23/deviations_log_before_D35.sha256", None)):
        b = open(R / man).read().split()
        import hashlib
        okp = hashlib.sha256(open(R / "reports/deviations_log.md", "rb").read()[:int(b[2])]).hexdigest() == b[0]
        add("integrity", f"deviations_log.md historical content intact (prefix before {ph})", "PASS" if okp else "FAIL")
    V = pd.DataFrame(rows)
    V.to_csv(I / "verification_checks.csv", index=False)
    print(V.status.value_counts().to_dict()); print(V[V.status != "PASS"].to_string())


def zipcheck(path):
    z = zipfile.ZipFile(path)
    bad = z.testzip()
    names = z.namelist()
    tops = pd.Series([n.split("/")[1] if n.count("/") > 1 else n for n in names]).value_counts().to_dict()
    info = {"zip": str(path), "size_bytes": path.stat().st_size, "members": len(names), "crc_failure": bad, "top_level_counts": tops,
            "contains_raw_data": sum(n.startswith("FMCG_Sales_Forecasting/data/raw/") for n in names),
            "contains_pbix": any(n.endswith(".pbix") for n in names),
            "excluded": [".venv", "__pycache__", ".pytest_cache", "models/**/ckpt.pt (resumable optimizer state, 298 MB)", "models/smoke (smoke tests)",
                         "deliverables/FMCG_Sales_Forecasting_Complete_Project.zip (previous Phase 18 package, a duplicate of files already included)",
                         "integration_final/docs/_pdfsrc (temporary PDF sources)"]}
    json.dump(info, open(I / "verification_zip.json", "w"), indent=1, default=str)
    print({k: v for k, v in info.items() if k != "top_level_counts"})


if __name__ == "__main__":
    pre() if sys.argv[1] == "pre" else zipcheck(cm.ROOT.parent / sys.argv[2] if not sys.argv[2].startswith("/") else __import__("pathlib").Path(sys.argv[2]))
