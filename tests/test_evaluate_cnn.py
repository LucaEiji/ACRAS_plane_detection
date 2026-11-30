"""Synthetic checks for the CNN evaluation outputs."""

import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from acras.models.cnn import SpectrogramCNN, SpectrogramCNNV2

scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(scripts))
try:
    spec = importlib.util.spec_from_file_location(
        "evaluate_cnn", scripts / "evaluate_cnn.py"
    )
    evaluate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate)
finally:
    sys.path.remove(str(scripts))


def test_aggregate_metrics_and_plots(tmp_path):
    result = evaluate.evaluate_predictions([0, 1, 1, 0], [0.1, 0.8, 0.4, 0.6], tmp_path)
    assert result["average_precision"] == pytest.approx(5 / 6)
    assert result["confusion_matrix"] == [[1, 1], [1, 1]]
    assert result["threshold_comparison"][3]["f1"] == pytest.approx(0.5)
    saved = json.loads((tmp_path / "validation_metrics.json").read_text())
    assert saved["confusion_matrix"] == [[1, 1], [1, 1]]
    for name in ("precision_recall.png", "threshold_scores.png", "confusion_matrix.png",
                 "threshold_comparison.csv"):
        assert (tmp_path / name).stat().st_size > 0


def test_history_and_no_positive_labels(tmp_path):
    metrics = {"loss": 1.0, "f1": 0.0, "pr_auc_average_precision": None}
    evaluate.plot_history(
        [{"epoch": 1, "train": metrics, "validation": metrics}], tmp_path
    )
    result = evaluate.evaluate_predictions([0, 0], [0.1, 0.8], tmp_path)
    assert result["average_precision"] is None
    for name in ("loss.png", "f1.png", "average_precision.png"):
        assert (tmp_path / name).stat().st_size > 0


@pytest.mark.parametrize("version", [None, "v2"])
def test_inference_uses_saved_split_and_normalization(tmp_path, monkeypatch, version):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    pl.DataFrame({
        "lf_spectrogram": [[[float(i)] * 2] * 2 for i in range(6)],
        "label": [0, 1, 0, 1, 0, 1],
        "window_start": [start + timedelta(minutes=i) for i in range(6)],
        "window_end": [start + timedelta(minutes=i, seconds=30) for i in range(6)],
    }).write_parquet(tmp_path / "windows.parquet")
    monkeypatch.setattr(evaluate, "PROJECT_ROOT", tmp_path)
    model = SpectrogramCNNV2(0.0) if version == "v2" else SpectrogramCNN((2,), 0.0)
    checkpoint = {
        "config": {
            "mode": "single_day",
            "train_files": ["windows.parquet"],
            "validation_files": [],
            "test_files": [],
            "feature": "lf_spectrogram",
            "timezone": "Europe/Zurich",
            "validation_fraction": 0.5,
            "batch_size": 2,
            "channels": [2],
            "dropout": 0.0,
        },
        "normalization": {"mean": 2.0, "std": 3.0},
        "model_state_dict": model.state_dict(),
    }
    if version is not None:
        checkpoint["config"]["model"] = version
    labels, probabilities = evaluate.validation_predictions(
        checkpoint, torch.device("cpu")
    )
    model.eval()
    with torch.inference_mode():
        inputs = torch.tensor([3.0, 4.0, 5.0]).view(3, 1, 1, 1).expand(-1, 1, 2, 2)
        expected = torch.sigmoid(model((inputs - 2.0) / 3.0)).tolist()
    assert labels == [1, 0, 1]
    assert np.allclose(probabilities, expected)
