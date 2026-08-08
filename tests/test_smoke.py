from __future__ import annotations

import numpy as np
import pandas as pd

from wesad_project.evaluation import metric_row
from wesad_project.features import accelerometer_features, get_feature_columns
from wesad_project.signal_processing import basic_stats


def test_basic_stats():
    result = basic_stats(np.array([1.0, 2.0, 3.0]), "x")
    assert result["x_mean"] == 2.0
    assert result["x_min"] == 1.0
    assert result["x_max"] == 3.0


def test_acc_feature_count():
    acc = np.ones((100, 3))
    result = accelerometer_features(acc)
    assert len(result) == 16


def test_feature_columns():
    frame = pd.DataFrame({"subject": ["S2"], "label": [1], "label_name": ["baseline"], "f1": [0.2]})
    assert get_feature_columns(frame) == ["f1"]


def test_metrics():
    result = metric_row(np.array([0, 1, 2]), np.array([0, 1, 2]))
    assert result["accuracy"] == 1.0
    assert result["macro_f1"] == 1.0
