"""Synthetic checks for the CNN baseline."""

import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from acras.models.cnn import SpectrogramCNN, build_model

spec = importlib.util.spec_from_file_location(
    "train_cnn", Path(__file__).resolve().parents[1] / "scripts" / "train_cnn.py"
)
train_cnn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_cnn)


def test_cnn_output_shape():
    assert SpectrogramCNN()(torch.zeros(3, 1, 30, 801)).shape == (3,)


def test_v2_updates_batch_norm_and_returns_logits():
    model = build_model("v2", (16, 32, 64), 0.3)
    norms = [
        layer for layer in model.modules() if isinstance(layer, torch.nn.BatchNorm2d)
    ]
    assert [layer.num_features for layer in norms] == [32, 64]
    logits = model(torch.randn(3, 1, 6, 9))
    assert logits.shape == (3,)
    logits.sum().backward()
    assert all(layer.num_batches_tracked.item() == 1 for layer in norms)
    with pytest.raises(ValueError, match="Unknown CNN model"):
        build_model("unknown", (16, 32, 64), 0.3)


def test_parquet_loading_normalization_and_splits(tmp_path):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    path = tmp_path / "windows.parquet"
    pl.DataFrame({
        "lf_spectrogram": [[[float(i), float(i + 1)]] for i in range(4)],
        "label": [0, 1, 0, 1],
        "window_start": [start + timedelta(minutes=i) for i in range(4)],
        "window_end": [start + timedelta(minutes=i, seconds=30) for i in range(4)],
    }).write_parquet(path)
    rows = train_cnn.load_windows([path], "lf_spectrogram", "Europe/Zurich")
    assert rows[0][0].shape == (1, 2)
    train, validation = train_cnn.chronological_split(rows, 0.5)
    assert max(row[3] for row in train) <= min(row[2] for row in validation)
    mean, std = train_cnn.normalization_stats(train)
    assert np.isclose(mean, 1.0)
    assert np.isclose(std, np.sqrt(0.5))
    normalized, _ = train_cnn.WindowDataset(validation, mean, std, (1, 2))[0]
    assert np.isclose(normalized[0, 0, 0].item(), (2.0 - mean) / std)
    with pytest.raises(ValueError, match="Calendar days must not overlap"):
        train_cnn.validate_days(train, validation)


def test_classification_metrics():
    metrics = train_cnn.classification_metrics([1, 0, 1], [1.0, 1.0, -1.0])
    assert metrics["confusion_matrix"] == [[0, 1], [1, 1]]
    assert np.isclose(metrics["pr_auc_average_precision"], 7 / 12)
    no_positive = train_cnn.classification_metrics([0], [0.0])
    assert no_positive["pr_auc_average_precision"] is None


def test_chronological_split_discards_overlapping_windows():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    spectrum = np.zeros((1, 2), dtype=np.float32)
    rows = [
        (spectrum, 0, start + timedelta(seconds=i * 10),
         start + timedelta(seconds=i * 10 + 30), start.date())
        for i in range(8)
    ]
    train, validation = train_cnn.chronological_split(rows, 0.5)
    assert max(row[3] for row in train) <= min(row[2] for row in validation)
    assert len(train) + len(validation) < len(rows)
