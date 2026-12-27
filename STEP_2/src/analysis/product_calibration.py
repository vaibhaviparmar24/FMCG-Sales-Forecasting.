"""Phase 8 step 2 - permutation calibration of the pair-level heuristic flags (frozen 7.4; D15 criterion; D19).

- One numpy Generator(PCG64(seed 42)); the 28,000 pairs are sorted by (store_id, product_id) and 1,000 are drawn
  without replacement with rng.choice.
- For copy c = 1..20 and each sampled pair (in sorted order) one rng.permutation of the pair's active-week rows
  (pre-activity weeks have no row and stay in place; interruption rows are shuffled with their week).
  Whole rows move: week type, units, lower-bound marker.
- Each flag is recomputed with the same functions as on the real data (product_patterns.drop_flags,
  discontinuation, spike_flags).
- Counts: flag-weeks for sudden drop and spike, flagged pairs for discontinuation; observed count on the same pairs.
- Distinguishable from chance  <=>  observed > all 20 null counts; empirical p = (1 + #{null >= observed}) / 21.

Run:  python -m src.analysis.product_calibration
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis import product_patterns as pp
from src.utils.config import load_config

FLAGS = ("sudden_drop", "discontinuation", "spike")
COUNT_UNIT = {"sudden_drop": "flag-weeks", "discontinuation": "flagged pairs", "spike": "flag-weeks"}


def flag_counts(T: np.ndarray, Y: np.ndarray, cfg: dict) -> dict:
    return {"sudden_drop": int(pp.drop_flags(T, Y, cfg)["flag"].sum()),
            "discontinuation": int(pp.discontinuation(T, pp.adi_from_types(T))[1].sum()),
            "spike": int(pp.spike_flags(T, Y)["flag"].sum())}


def sample_pairs(keys: pd.DataFrame, cfg: dict) -> tuple[np.random.Generator, np.ndarray]:
    za = cfg["zero_sales_analysis"]
    rng = np.random.Generator(np.random.PCG64(cfg["training"]["seeds"][0]))
    assert keys.equals(keys.sort_values(["store_id", "product_id"]).reset_index(drop=True))
    idx = np.sort(rng.choice(len(keys), size=za["permutation_pairs_sample"], replace=False))
    return rng, idx


def permute_copy(T: np.ndarray, Y: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    Tp, Yp = T.copy(), Y.copy()
    for r in range(len(T)):
        cols = np.flatnonzero(T[r] != pp.PA)
        perm = cols[rng.permutation(len(cols))]
        Tp[r, cols] = T[r, perm]
        Yp[r, cols] = Y[r, perm]
    return Tp, Yp


def run(cfg: dict | None = None, d: dict | None = None, verbose: bool = True) -> dict:
    cfg = cfg or load_config()
    za = cfg["zero_sales_analysis"]
    d = d or pp.load_dense(cfg)
    rng, idx = sample_pairs(d["keys"], cfg)
    T, Y = d["T"][idx], d["Y"][idx]
    observed = flag_counts(T, Y, cfg)
    nulls = []
    for c in range(1, za["permutation_copies"] + 1):
        Tp, Yp = permute_copy(T, Y, rng)
        for f, v in flag_counts(Tp, Yp, cfg).items():
            nulls.append({"flag": f, "copy": c, "null_count": v})
    nulls = pd.DataFrame(nulls)
    rows = []
    for f in FLAGS:
        nc = nulls.loc[nulls.flag == f, "null_count"].to_numpy()
        ge = int((nc >= observed[f]).sum())
        dist = bool(observed[f] > nc.max())
        note = ""
        if f == "spike":
            note = ("degenerate by construction: the spike set depends only on the multiset of non-zero values, "
                    "which a permutation does not change; spikes are descriptive only (D19)")
        rows.append({"flag": f, "count_unit": COUNT_UNIT[f], "pairs": len(idx), "copies": za["permutation_copies"],
                     "seed": cfg["training"]["seeds"][0], "rng": "numpy Generator(PCG64)",
                     "observed": observed[f], "null_mean": nc.mean(), "null_min": int(nc.min()),
                     "null_max": int(nc.max()), "n_null_ge_observed": ge, "empirical_p": (1 + ge) / (len(nc) + 1),
                     "distinguishable": dist,
                     "decision": ("descriptive only (degenerate calibration)" if f == "spike"
                                  else "enters root-cause table" if dist
                                  else "descriptive only (not distinguishable from chance)"),
                     "note": note})
    cal = pd.DataFrame(rows)
    od = pp.out_dir(cfg)
    cal.to_csv(od / "permutation_calibration_pair_flags.csv", index=False)
    nulls.to_csv(od / "permutation_null_counts_pair_flags.csv", index=False)
    d["keys"].iloc[idx][["store_id", "product_id"]].to_csv(od / "calibration_sample_pairs.csv", index=False)
    if verbose:
        print(cal[["flag", "observed", "null_min", "null_max", "empirical_p", "decision"]].to_string(index=False))
    return {"calibration": cal, "nulls": nulls, "sample_idx": idx}


if __name__ == "__main__":
    run()
