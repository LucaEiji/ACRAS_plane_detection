"""Exercise aligned window loading and training-only normalization."""

import numpy as np
import polars as pl
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from acras.data.sonic_feature_dataset import SonicFeatureDataset
from acras.training import move_inputs_to_device, run_epoch


def _write_day(path, offset):
    pl.DataFrame(
        {
            "lf_spectrogram": [
                np.full((2, 801), offset + value).tolist() for value in (0, 2)
            ],
            "lf_azimuth": [
                np.full((2, 180), offset + value).tolist() for value in (10, 14)
            ],
            "lf_elevation": [
                np.full((2, 45), offset + value).tolist() for value in (20, 26)
            ],
            "vlf_spectrogram": [
                np.full((2, 200), offset + value).tolist() for value in (-40, -30)
            ],
            "label": [0, 1],
        }
    ).write_parquet(path)


def test_aligned_inputs_and_training_normalization(tmp_path):
    train, validation = tmp_path / "train.parquet", tmp_path / "val.parquet"
    _write_day(train, 0)
    _write_day(validation, 100)

    features = ["lf_spectrogram", "lf_azimuth", "lf_elevation"]
    training = SonicFeatureDataset([train], time_bins=2, features=features)
    stats = training.fit_normalization()
    assert stats["lf_spectrogram"] == pytest.approx({"mean": 1.0, "std": 1.0})
    assert stats["lf_azimuth"] == pytest.approx({"mean": 12.0, "std": 2.0})
    assert stats["lf_elevation"] == pytest.approx({"mean": 23.0, "std": 3.0})

    inputs, label = training[1]
    assert {key: tuple(value.shape) for key, value in inputs.items()} == {
        "lf": (2, 801),
        "azimuth": (2, 180),
        "elevation": (2, 45),
    }
    assert all(value.dtype == torch.float32 for value in inputs.values())
    assert inputs["lf"][0, 0].item() == pytest.approx(1.0)
    assert label.item() == 1.0

    held_out = SonicFeatureDataset(
        [validation], time_bins=2, features=features, normalization=stats
    )
    assert held_out[0][0]["lf"][0, 0].item() == pytest.approx(99.0)


def test_one_selected_feature_uses_tensor(tmp_path):
    file = tmp_path / "day.parquet"
    _write_day(file, 0)
    lf, _ = SonicFeatureDataset([file], time_bins=2)[0]
    azimuth, _ = SonicFeatureDataset([file], time_bins=2, features=["lf_azimuth"])[0]
    assert lf.shape == (2, 801)
    assert azimuth.shape == (2, 180)


def test_vlf_spectrum_has_independent_normalization_and_no_direction(tmp_path):
    file = tmp_path / "day.parquet"
    _write_day(file, 0)
    dataset = SonicFeatureDataset(
        [file],
        time_bins=2,
        features=["lf_spectrogram", "lf_azimuth", "lf_elevation", "vlf_spectrogram"],
    )
    stats = dataset.fit_normalization()
    assert stats["vlf_spectrogram"] == pytest.approx({"mean": -35.0, "std": 5.0})
    inputs, _ = dataset[1]
    assert set(inputs) == {"lf", "azimuth", "elevation", "vlf"}
    assert inputs["vlf"].shape == (2, 200)
    torch.testing.assert_close(inputs["vlf"], torch.ones(2, 200))


def test_mapping_inputs_reach_model_in_epoch(tmp_path):
    file = tmp_path / "day.parquet"
    _write_day(file, 0)

    class MappingModel(nn.Module):
        def forward(self, inputs):
            assert set(inputs) == {"lf", "azimuth", "elevation"}
            return inputs["lf"].mean(dim=(1, 2)) - 1

    dataset = SonicFeatureDataset(
        [file],
        time_bins=2,
        features=["lf_spectrogram", "lf_azimuth", "lf_elevation"],
    )
    loader = DataLoader(dataset, batch_size=2)
    metrics = run_epoch(MappingModel(), loader, nn.BCEWithLogitsLoss(), "cpu")
    assert metrics["count"] == 2
    assert metrics["f1"] == 1.0
    inputs, _ = next(iter(loader))
    moved = move_inputs_to_device(inputs, "cpu")
    assert moved.keys() == inputs.keys()
    assert all(value.device.type == "cpu" for value in moved.values())


def test_transform_changes_training_sample_only(tmp_path):
    file = tmp_path / "day.parquet"
    _write_day(file, 0)
    features = ["lf_spectrogram", "lf_azimuth", "lf_elevation"]

    def mark_azimuth(inputs):
        return {**inputs, "azimuth": inputs["azimuth"] + 1}

    training = SonicFeatureDataset(
        [file], time_bins=2, features=features, transform=mark_azimuth
    )
    evaluation = SonicFeatureDataset([file], time_bins=2, features=features)
    training_inputs, training_label = training[0]
    evaluation_inputs, evaluation_label = evaluation[0]
    torch.testing.assert_close(
        training_inputs["azimuth"], evaluation_inputs["azimuth"] + 1
    )
    torch.testing.assert_close(training_inputs["lf"], evaluation_inputs["lf"])
    torch.testing.assert_close(
        training_inputs["elevation"], evaluation_inputs["elevation"]
    )
    torch.testing.assert_close(training_label, evaluation_label)
