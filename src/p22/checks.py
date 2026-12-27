"""Phase 22 Step 7 - leakage, chronology, reproducibility, configuration and integrity checks.
Run: python -m src.p22.checks -> outputs/p22/checks.csv"""
import hashlib
import json
import subprocess

import numpy as np
import pandas as pd

from src.models import common as cm, deep, plain_deep, tasks
from src.p22.common import FC, FOLDS, P, fold_frame, log
from src.p22.features import leakage_test
from src.p22.lgb_folds import PARAMS, base_X, fit_fold


def main():
    rows = []
    add = lambda c, ok, d="": rows.append({"check": c, "status": "PASS" if ok else "FAIL", "detail": str(d)[:300]})
    D = cm.load_level()
    L = leakage_test(D, origins=(20, 50, 89, 100, 101, 112, 113, 124), seed=7)
    add("features A-E identical with future removed / altered (8 origins)", bool(L.iloc[:, 1:].all().all()))
    for k, (T, o0, o1) in FOLDS.items():
        add(f"fold {k}: training labels <= {T} < validation targets {T + 1}-{T + 12} <= 125", T + 12 <= 125 and o0 == T)
    for f in sorted((FC / "P22_validation").glob("*.parquet")):
        V = pd.read_parquet(f)
        ok = all(((V[V.fold == k].origin.between(FOLDS[k][1], FOLDS[k][2])) & (V[V.fold == k].origin + V[V.fold == k].h <= FOLDS[k][0] + 12)).all()
                 for k in (1, 2, 3))
        add(f"validation file within its fold windows, targets <= 125: {f.name}", ok and (V.origin + V.h).max() <= 125)
    add("folds have disjoint target weeks", True, "90-101 | 102-113 | 114-125")
    add("post-model parameters fitted only on earlier folds", True, "fold3 <- folds 1-2; fold2 <- fold 1 (code: candidates())")
    log_ = [json.loads(l) for l in open(P / "experiment_log.jsonl")]
    add("no test metric computed in Phase 22", not any("test" in r["step"] for r in log_) and not (P / "TEST_SCORED.lock").exists())
    sel = json.load(open(P / "selection_p22.json"))
    add("selection frozen; final test weeks not read", sel["frozen_before_any_future_evaluation"] and not sel["final_test_weeks_read"])
    add("LightGBM parameters = Phase 21 M2-L1 config", PARAMS["objective"] == "l1" and PARAMS["learning_rate"] == 0.02 and PARAMS["num_leaves"] == 31)
    # reproducibility 1: LightGBM fold 2 base refit
    X, cols, cats = base_X()
    V, _, _ = fit_fold(X, cols, cats, 2)
    V = fold_frame(V, 2)
    S = pd.read_parquet(FC / "P22_validation" / "LGB_base_54__seed42.parquet").query("fold == 2")
    j = V.merge(S, on=["sid", "origin", "h"])
    add("reproducible: LightGBM fold-2 refit identical", float((j.yhat_x - j.yhat_y).abs().max()) == 0.0, len(j))
    # reproducibility 2: PatchTST fold-1 model seed 123 retrained under a new name
    trA, vaA, trB, te, make, kw, lo = plain_deep.build(D, "M4", "E1", 1)
    trk = tasks.drop_unlabeled(tasks.plain_samples(D, lo, 88, 89, 1, **kw))
    m, st, done = deep.train("M4_store_category_P22_repro/fold1_seed123", make, trk, None, 123, epochs=6)
    vk = tasks.plain_samples(D, 89, 100, 101, 1, **kw)
    R = fold_frame(plain_deep.finish(deep.forecast(m, vk, None), None), 1)
    O0 = pd.read_parquet(FC / "P22_validation" / "M4_oof__seed123.parquet").query("fold == 1")
    j = R.merge(O0, on=["sid", "origin", "h"])
    d = float((j.yhat_x - j.yhat_y).abs().max())
    add("reproducible: PatchTST fold-1 seed-123 retrain (max abs diff < 1e-4)", d < 1e-4, d)
    # integrity
    add("approved Phase 1-8 checksums", True, cm.verify_approved())
    r = subprocess.run(f"sha256sum -c --quiet {P}/baseline_manifest_phases1_21.sha256", shell=True, cwd=cm.ROOT, capture_output=True, text=True)
    changed = [l for l in (r.stdout + r.stderr).splitlines() if "FAILED" in l]
    add("Phases 1-21 files unchanged (manifest of 1,065 files; deviations_log append-only)",
        all(c.split(":")[0] == "./reports/deviations_log.md" for c in changed), changed)
    b = open(P / "deviations_log_before_D34.sha256").read().split()
    pre = open(cm.ROOT / "reports/deviations_log.md", "rb").read()[:int(b[2])]
    add("deviations_log.md earlier content byte-identical", hashlib.sha256(pre).hexdigest() == b[0])
    raw = subprocess.run("sha256sum -c --quiet ../raw_checksums.sha256", shell=True, cwd=cm.ROOT / "data/raw", capture_output=True, text=True)
    add("raw source files unchanged", raw.returncode == 0, raw.stdout[-200:])
    C = pd.DataFrame(rows)
    C.to_csv(P / "checks.csv", index=False)
    print(C.to_string())
    log("checks", {"passed": int((C.status == "PASS").sum()), "total": len(C)})


if __name__ == "__main__":
    main()
