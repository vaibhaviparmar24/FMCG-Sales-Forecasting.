"""Phase 22 - out-of-fold PatchTST (M4) forecasts for folds 1-2 (D34): E1 architecture and loss, trained on labels <= T_k
for exactly the E1 best-epoch count per seed (as in the frozen M6 out-of-fold protocol). Fold 3 = existing E1 stage-A forecasts.
Run: python -m src.p22.m4_folds -> forecasts P22_validation/M4_oof__seed<s> (folds 1-3)"""
import json

import pandas as pd

from src.models import common as cm, deep, plain_deep, tasks
from src.p22.common import FC, FOLDS, log, fold_frame


def main():
    D = cm.load_level()
    trA, vaA, trB, te, make, kw, lo = plain_deep.build(D, "M4", "E1", 1)
    for s in cm.SEEDS:
        E = int(json.load(open(cm.ROOT / f"models/M4_store_category_E1/foldA_seed{s}/history.json"))["best_epoch"])
        parts = [fold_frame(pd.read_parquet(FC / "validation_fold3" / f"M4__seed{s}.parquet"), 3)]
        info = {"seed": s, "epochs": E}
        for k in (1, 2):
            T, o0, o1 = FOLDS[k]
            trk = tasks.drop_unlabeled(tasks.plain_samples(D, lo, T - 1, T, 1, **kw))
            assert (trk.t0 <= T - 1).all()
            m, st, done = deep.train(f"M4_store_category_P22_fold{k}/seed{s}", make, trk, None, s, epochs=E)
            assert done
            vk = tasks.plain_samples(D, o0, o1, T + 12, 1, **kw)
            V = plain_deep.finish(deep.forecast(m, vk, None), None)
            parts.append(fold_frame(V, k))
            info[f"fold{k}_train_samples"] = len(trk); info[f"fold{k}_seconds"] = st["secs"]
        out = pd.concat(parts, ignore_index=True)[["sid", "origin", "h", "yhat", "fold"]]
        p = FC / "P22_validation" / f"M4_oof__seed{s}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(p, index=False)
        log(f"m4_folds/seed{s}", info)


if __name__ == "__main__":
    print(cm.verify_approved()); main(); print(cm.verify_approved())
