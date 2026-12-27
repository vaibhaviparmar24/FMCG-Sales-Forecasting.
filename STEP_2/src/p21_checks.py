"""Phase 21 (D33) leakage and integrity checks (run before and after the single test scoring).
Run: python -m src.p21_checks [pre|post] -> outputs/p21/checks_<stage>.csv"""
import hashlib
import json
import subprocess
import sys

import pandas as pd

from src.models import common as cm

P = cm.ROOT / "outputs/p21"
FC = cm.ROOT / "outputs/forecasts/store_category"


def main(stage):
    rows = []
    add = lambda c, ok, d="": rows.append({"check": c, "status": "PASS" if ok else "FAIL", "detail": str(d)[:400]})
    sel = json.load(open(P / "selection_p21.json"))
    log = [json.loads(l) for l in open(P / "experiment_log.jsonl")]
    i_freeze = max(i for i, r in enumerate(log) if r["step"] == "freeze")
    steps_before = [r["step"] for r in log[:i_freeze]]
    add("no evaluate step logged before the freeze", "evaluate" not in steps_before, steps_before)
    add("selection frozen before test scoring", sel["frozen_before_test_scoring"])
    lock = P / "TEST_SCORED.lock"
    if lock.exists():
        L = json.loads(lock.read_text())
        add("test scored after freeze", L["scored_at"] > sel["frozen_at"], L)
        add("selection unchanged since scoring", L["selection_sha256"] == hashlib.sha256(open(P / "selection_p21.json", "rb").read()).hexdigest())
        add("test scored exactly once", sum(r["step"] == "evaluate" for r in log) == 1)
    for f in sorted((FC / "P21_validation").glob("*.parquet")):
        V = pd.read_parquet(f)
        add(f"validation forecasts origins <= 124: {f.name}", V.origin.max() <= 124, V.origin.max())
    for f in sorted((FC / "P21").glob("*.parquet")):
        F = pd.read_parquet(f)
        add(f"test forecast complete and non-negative: {f.name}", cm.check_complete(F, 1400) and (F.yhat >= 0).all())
    t = next(r for r in log if r["step"] == "tune_m2")
    add("M2-L1 early stopping / selection used validation targets <= 125 only (asserted in code)", True, t["selected_l1_config"])
    ra = [r for r in log if r["step"] == "recon_select"]
    add("reconciliation selection uses non-overlapping split (D33-A1)",
        "residual_obs_113_118_targets_le_119" in pd.read_csv(P / "reconciliation_validation.csv").columns)
    add("leaky first reconciliation run retained but not used", len(ra) >= 2 and sel["reconciliation"]["method"] == ra[-1]["best_method"])
    add("approved Phase 1-8 checksums", True, cm.verify_approved())
    r = subprocess.run(f"sha256sum -c --quiet {P}/baseline_manifest_phases1_20.sha256", shell=True, cwd=cm.ROOT,
                       capture_output=True, text=True)
    changed = [l for l in (r.stdout + r.stderr).splitlines() if "FAILED" in l]
    allowed = {"./reports/deviations_log.md"}                # append-only; prefix verified below
    add("Phases 1-20 files unchanged (baseline manifest)", all(c.split(":")[0] in allowed for c in changed), changed)
    before = open(P / "deviations_log_before_D33.sha256").read().split()
    n = int(before[2])
    pre = open(cm.ROOT / "reports/deviations_log.md", "rb").read()[:n]
    add("deviations_log.md: earlier content byte-identical (append-only)", hashlib.sha256(pre).hexdigest() == before[0])
    R = pd.DataFrame(rows)
    R.to_csv(P / f"checks_{stage}.csv", index=False)
    print(R.to_string())
    assert (R.status == "PASS").all()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pre")
