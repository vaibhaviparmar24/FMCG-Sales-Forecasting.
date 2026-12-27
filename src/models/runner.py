"""Two-stage deep-model protocol (frozen 3.1 test protocol + 11.3 run limits; operational details in D23):
  stage A  fold 3: train on samples with labels <= week 113, early stopping (patience 5, max 50 epochs) on the
           validation samples (origins 113-124, labels <= 125)  -> best epoch E*
  stage B  final: train on samples with labels <= 125 for exactly E* epochs, then freeze and forecast set O.
The test period is never used for any decision."""
from __future__ import annotations

import time

from src.models import common as cm, deep


def two_stage(name, make_model, S_trA, S_vaA, S_trB, seed, qs=None, cfg_train=None, lr=1e-3):
    t = time.time()
    mA, stA, doneA = deep.train(f"{name}/foldA_seed{seed}", make_model, S_trA, S_vaA, seed, qs=qs, lr=lr)
    assert doneA, "stage A not finished"
    E = max(1, int(stA["best_epoch"]))
    tB = time.time()
    mB, stB, doneB = deep.train(f"{name}/final_seed{seed}", make_model, S_trB, None, seed, epochs=E, qs=qs, lr=lr)
    assert doneB
    info = {"best_epoch": E, "stageA_epochs_run": stA["epoch"], "stageA_best_val_loss": stA["best"],
            "stageA_seconds": stA["secs"], "final_seconds": stB["secs"], "total_seconds": time.time() - t,
            "n_train_A": len(S_trA), "n_val_A": len(S_vaA), "n_train_final": len(S_trB),
            "params": sum(p.numel() for p in mB.parameters()), "lr": lr}
    cm.log_run(f"{name}/seed{seed}", info)
    return mA, mB, info
