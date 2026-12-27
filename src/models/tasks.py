"""Sample builders shared by the deep models (origins, labels, masks; frozen methodology 3.1-3.6, 5.0)."""
from __future__ import annotations

import numpy as np

from src.models.common import H, N_WEEKS
from src.models.deep import W, Samples


def labels(D: dict, sids, t0s, F: int, start: int = 1) -> np.ndarray:
    """y at t0+1..t0+12; NaN for missing classes, targets beyond the fit window F or week 156."""
    sids, t0s = np.asarray(sids), np.asarray(t0s)
    tw = t0s[:, None] + np.arange(1, H + 1)
    lab = D["Y"][sids[:, None], np.minimum(tw, N_WEEKS) - 1].astype(np.float32)
    lab[(tw > F) | (tw > N_WEEKS)] = np.nan
    return lab


def plain_origins(D: dict, lo: int, hi: int, start: int = 1):
    """All (series, origin) with a full 52-week window inside the series (t0 >= max(s_i, start) + 51)."""
    sids, t0s = [], []
    for i in range(len(D["Y"])):
        a = max(lo, max(int(D["s"][i]), start) + W - 1)
        for t in range(a, hi + 1):
            sids.append(i); t0s.append(t)
    return np.array(sids, dtype=int), np.array(t0s, dtype=int)


def plain_samples(D: dict, lo: int, hi: int, F: int, start: int = 1, **kw) -> Samples:
    sids, t0s = plain_origins(D, lo, hi, start)
    past = D["YF"][sids[:, None], t0s[:, None] - W + np.arange(W)]
    return Samples(D, sids, t0s, past, labels(D, sids, t0s, F), **kw)


def drop_unlabeled(S: Samples) -> Samples:
    keep = ~np.isnan(S.label).all(1)
    for a in ("sid", "t0", "past", "label", "base"):
        setattr(S, a, getattr(S, a)[keep])
    return S


def subset(S: Samples, mask) -> Samples:
    import copy
    T = copy.copy(S)
    for a in ("sid", "t0", "past", "label", "base"):
        setattr(T, a, getattr(S, a)[mask])
    return T
