"""Synthetic checks for the CNN architectures and window helpers."""

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
import torch

from acras.data import cnn_windows
from acras.models.cnn import build_model


@pytest.mark.parametrize(
    ("version", "channels"), [("v1", [16, 32, 64]), ("v2", [32, 64])]
)
def test_cnn_output_shape(version, channels):
    model = build_model(version, (16, 32, 64), 0.3).eval()
    convolutions = [
        layer for layer in model.modules() if isinstance(layer, torch.nn.Conv2d)
    ]
    assert [layer.out_channels for layer in convolutions] == channels
    with torch.inference_mode():
        assert model(torch.zeros(3, 1, 30, 801)).shape == (3,)


def test_v2_updates_batch_norm_and_returns_logits():
    model = build_model("v2", (16, 32, 64), 0.3)
    norms = [
        layer for layer in model.modules() if isinstance(layer, torch.nn.BatchNorm2d)
    ]
    assert [layer.num_features for layer in norms] == [32, 64]
    logits = model(torch.randn(3, 1, 6, 9))
    assert logits.shape == (3,)
    logits.sum().backward()
    for layer in norms:
        assert layer.num_batches_tracked is not None
        assert layer.num_batches_tracked.item() == 1
    with pytest.raises(ValueError, match="Unknown CNN model"):
        build_model("unknown", (16, 32, 64), 0.3)


def test_parquet_loading_normalization_and_splits(tmp_path):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    path = tmp_path / "windows.parquet"
    pl.DataFrame(
        {
            "lf_spectrogram": [[[float(i), float(i + 1)]] for i in range(4)],
            "label": [0, 1, 0, 1],
            "window_start": [start + timedelta(minutes=i) for i in range(4)],
            "window_end": [start + timedelta(minutes=i, seconds=30) for i in range(4)],
        }
    ).write_parquet(path)
    rows = cnn_windows.load_windows([path], "lf_spectrogram", "Europe/Zurich")
    assert rows[0][0].shape == (1, 2)
    train, validation = cnn_windows.chronological_split(rows, 0.5)
    assert max(row[3] for row in train) <= min(row[2] for row in validation)
    mean, std = cnn_windows.normalization_stats(train)
    assert np.isclose(mean, 1.0)
    assert np.isclose(std, np.sqrt(0.5))
    normalized, _ = cnn_windows.WindowDataset(validation, mean, std, (1, 2))[0]
    assert np.isclose(normalized[0, 0, 0].item(), (2.0 - mean) / std)
    with pytest.raises(ValueError, match="Calendar days must not overlap"):
        cnn_windows.validate_days(train, validation)


def test_chronological_split_discards_overlapping_windows():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    spectrum = np.zeros((1, 2), dtype=np.float32)
    rows = [
        (
            spectrum,
            0,
            start + timedelta(seconds=i * 10),
            start + timedelta(seconds=i * 10 + 30),
            start.date(),
        )
        for i in range(8)
    ]
    train, validation = cnn_windows.chronological_split(rows, 0.5)
    assert max(row[3] for row in train) <= min(row[2] for row in validation)
    assert len(train) + len(validation) < len(rows)
