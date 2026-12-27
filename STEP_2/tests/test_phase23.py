"""Phase 23 (D35) unit tests."""
import json

import numpy as np
import pandas as pd

from src.p23 import experiments as X


def test_scale_fit_uses_only_given_rows():
    d = pd.DataFrame({"g": ["a"] * 4, "y": [1.0, 1, 1, 1]})
    f = X.fit_scale(d, pd.Series([2.0, 2, 2, 2], index=d.index), "g", X.G_A)
    assert f["a"] == 0.8                                       # lowest grid value: closest to y = 1 within [0.80, 1.10]


def test_apply_scale_defaults_to_one():
    ev = pd.DataFrame({"g": ["a", "zzz"]})
    assert np.allclose(X.apply_scale(ev, np.array([1.0, 1.0]), "g", {"a": 0.9}), [0.9, 1.0])


def test_selection_frozen_no_test():
    s = json.load(open(X.P / "selection_p23.json"))
    assert s["frozen_before_any_future_evaluation"] and not s["final_test_weeks_read"] and not s["test_metrics_computed"]
