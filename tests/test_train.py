import json
import sys

import pytest

import train
from model import get_model


def test_model_size():
    model = get_model((128, 128), num_classes=2, n_channels=1)
    assert model.count_params() == 2_058_114
    assert model.output_shape == (None, 128, 128, 2)


@pytest.mark.parametrize("split, run_name", [("patient", "patient_fold0"), ("slice", "slice")])
def test_training_runs_end_to_end(synthetic_dataset, tmp_path, monkeypatch, split, run_name):
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--data-dir", str(synthetic_dataset), "--output-dir", str(tmp_path),
        "--split", split, "--n-folds", "3", "--epochs", "1",
    ])
    train.main()
    results = json.loads((tmp_path / run_name / "metrics.json").read_text())
    assert set(results["overall"]) == {"dice", "iou", "precision", "recall"}
    assert (tmp_path / run_name / "model.keras").exists()
