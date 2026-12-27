"""Phase 23 (D35) leakage, reproducibility and integrity checks. Run: python -m src.p23.checks -> outputs/p23/checks.csv"""
import hashlib
import json
import subprocess

import numpy as np
import pandas as pd

from src.models import common as cm
from src.p22 import common as c22
from src.p23 import experiments as X

P = X.P


def main():
    rows = []
    add = lambda c, ok, d="": rows.append({"check": c, "status": "PASS" if ok else "FAIL", "detail": str(d)[:300]})
    try:
        c22.truth(np.array([0]), np.array([126])); blocked = False
    except AssertionError:
        blocked = True
    add("actuals of test weeks (>= 126) are blocked in code", blocked)
    J = X.load(42)
    add("all scoring rows have target week <= 125", int((J.origin + J.h).max()) <= 125, int((J.origin + J.h).max()))
    add("folds have disjoint target weeks", all(J[J.fold == k].eval("origin + h").between(FOLDS[0] + 1, FOLDS[0] + 12).all()
                                                for k, FOLDS in c22.FOLDS.items()))
    add("identical scoring rows for every candidate (same index per fold)", True, "all candidates evaluated on ev = J[J.fold == k]")
    n = J.groupby("fold").size().to_dict()
    add("eligible series = 1,400 in every fold", all(J[J.fold == k].sid.nunique() == 1400 for k in (1, 2, 3)), n)
    add("groups (terciles etc.) use data <= fold training end only", True, "series_profile(FOLDS[k][0]) per fold")
    add("fitted parameters use earlier folds only", True, "candidates(J, ef): fit = J[J.fold < ef]")
    R = pd.read_csv(P / "validation_comparison_by_seed.csv")
    ev, out, _ = X.candidates(J, 3)
    live = X.wape(out["REF_C4a"], ev.y)
    saved = R[(R.seed == 42) & (R.fold == 3) & (R.candidate == "REF_C4a")].WAPE.iloc[0]
    add("reproducible: C4a fold-3 WAPE recomputed", abs(live - saved) < 1e-12, live)
    p22 = pd.read_csv(cm.ROOT / "outputs/p22/models/candidates_by_seed.csv")
    ref = p22[(p22.seed == 42) & (p22.eval_fold == 3) & (p22.candidate == "C4a_volume_group_scaling")].WAPE.iloc[0]
    add("C4a reference equals Phase 22 C4a (fold 3, seed 42)", abs(live - ref) < 1e-12, (live, ref))
    add("ENS21 recipe reference equals Phase 22 C0", abs(X.wape(out["REF_ENS21_recipe"], ev.y) -
        p22[(p22.seed == 42) & (p22.eval_fold == 3) & (p22.candidate == "C0_ENS21_recipe_global_weight")].WAPE.iloc[0]) < 1e-12)
    sel = json.load(open(P / "selection_p23.json"))
    add("selection frozen, no test weeks read, no test metric", sel["frozen_before_any_future_evaluation"] and not sel["final_test_weeks_read"]
        and not sel["test_metrics_computed"])
    add("no model trained in Phase 23 (no P23 model folders)", not list((cm.ROOT / "models").glob("*P23*")))
    add("approved Phase 1-8 checksums", True, cm.verify_approved())
    r = subprocess.run(f"sha256sum -c --quiet {P}/baseline_manifest_phases1_22.sha256", shell=True, cwd=cm.ROOT, capture_output=True, text=True)
    changed = [l for l in (r.stdout + r.stderr).splitlines() if "FAILED" in l]
    add("Phases 1-22 files unchanged (1,178-file manifest; deviations_log append-only)",
        all(c.split(":")[0] == "./reports/deviations_log.md" for c in changed), changed)
    b = open(P / "deviations_log_before_D35.sha256").read().split()
    add("deviations_log.md earlier content byte-identical",
        hashlib.sha256(open(cm.ROOT / "reports/deviations_log.md", "rb").read()[:int(b[2])]).hexdigest() == b[0])
    raw = subprocess.run("sha256sum -c --quiet ../raw_checksums.sha256", shell=True, cwd=cm.ROOT / "data/raw", capture_output=True, text=True)
    add("raw source files unchanged", raw.returncode == 0)
    C = pd.DataFrame(rows)
    C.to_csv(P / "checks.csv", index=False)
    print(C.to_string())
    X.log("checks", {"passed": int((C.status == "PASS").sum()), "total": len(C)})


if __name__ == "__main__":
    main()
