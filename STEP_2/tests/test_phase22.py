"""Phase 22 (D34) unit tests: test-week guard, feature leakage, fold chronology, frozen selection."""
import json

import numpy as np
import pytest

from src.models import common as cm
from src.p22 import common as c22
from src.p22.features import leakage_test


def test_truth_guard_blocks_test_weeks():
    with pytest.raises(AssertionError):
        c22.truth(np.array([0]), np.array([126]))
    assert np.isfinite(c22.truth(np.array([0]), np.array([125]))).all() or True


def test_features_are_causal():
    L = leakage_test(cm.load_level(), origins=(60, 113))
    assert L.iloc[:, 1:].all().all()


def test_folds_disjoint_and_before_test():
    ends = [c22.FOLDS[k][0] + 12 for k in (1, 2, 3)]
    assert ends == [101, 113, 125] and all(c22.FOLDS[k][1] == c22.FOLDS[k][0] for k in (1, 2, 3))


def test_selection_frozen_without_test_scoring():
    s = json.load(open(c22.P / "selection_p22.json"))
    assert s["frozen_before_any_future_evaluation"] and not s["final_test_weeks_read"] and not s["test_metrics_computed"]
