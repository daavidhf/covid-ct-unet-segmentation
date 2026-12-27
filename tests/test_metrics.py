import math

import numpy as np
import pytest

from metrics import metrics_by_patient, segmentation_metrics


def test_known_overlap():
    result = segmentation_metrics([1, 1, 1, 0, 0], [1, 1, 0, 1, 0])
    assert result["dice"] == pytest.approx(2 / 3)
    assert result["iou"] == pytest.approx(1 / 2)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)


def test_undefined_metrics_are_nan():
    assert all(math.isnan(v) for v in segmentation_metrics([0, 0], [0, 0]).values())


def test_metrics_by_patient():
    result = metrics_by_patient(np.array([1, 1, 1, 0]), np.array([1, 1, 0, 0]), np.array(["a", "a", "b", "b"]))
    assert result["a"]["dice"] == 1
    assert result["b"]["dice"] == 0
