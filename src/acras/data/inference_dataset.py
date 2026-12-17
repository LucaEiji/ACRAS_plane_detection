"""Create normalized sliding acoustic windows in memory for inference."""

from datetime import timedelta

import numpy as np
import torch
from torch.utils.data import Dataset

from acras.data.sonic_feature_dataset import FEATURE_WIDTHS, INPUT_NAMES


class InferenceDataset(Dataset):
    """Build complete, one-second-stride windows from SONIC observations."""

    def __init__(
        self,
        observations,
        *,
        mean=0.0,
        std=1.0,
        window_seconds=30,
        features=("lf_spectrogram",),
        normalization=None,
    ):
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
            raise ValueError("mean and std must be finite, with std > 0")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")

        self.features = tuple(features)
        if (
            not self.features
            or len(set(self.features)) != len(self.features)
            or any(name not in FEATURE_WIDTHS for name in self.features)
        ):
            raise ValueError("Select distinct supported SONIC features")
        self.normalization = (
            normalization
            if normalization is not None
            else {name: {"mean": mean, "std": std} for name in self.features}
        )
        if set(self.normalization) != set(self.features):
            raise ValueError("Normalization must match selected features")
        for name, stats in self.normalization.items():
            if (
                set(stats) != {"mean", "std"}
                or not np.isfinite(stats["mean"])
                or not np.isfinite(stats["std"])
                or stats["std"] <= 0
            ):
                raise ValueError(f"Invalid normalization for {name}")
        self.mean = float(mean)
        self.std = float(std)
        self.window_seconds = window_seconds
        self.samples = {}
        self.windows = []

        for (station_id,), station in observations.sort("time").group_by(
            "station_id", maintain_order=True
        ):
            samples = {}
            for time, *values in station.select("time", *self.features).iter_rows():
                if time is None or any(value is None for value in values):
                    continue
                arrays = {
                    name: np.asarray(value, dtype=np.float32)
                    for name, value in zip(self.features, values)
                }
                if all(
                    array.shape == (FEATURE_WIDTHS[name],) and np.isfinite(array).all()
                    for name, array in arrays.items()
                ):
                    samples[time] = arrays
            self.samples[station_id] = samples
            for start in sorted(samples):
                times = [start + timedelta(seconds=i) for i in range(window_seconds)]
                if all(time in samples for time in times):
                    self.windows.append((station_id, start))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        station_id, start = self.windows[index]
        samples = self.samples[station_id]
        tensors = {}
        for name in self.features:
            array = np.stack(
                [
                    samples[start + timedelta(seconds=i)][name]
                    for i in range(self.window_seconds)
                ]
            )
            stats = self.normalization[name]
            normalized = (array - stats["mean"]) / stats["std"]
            tensors[INPUT_NAMES[name]] = torch.from_numpy(
                np.ascontiguousarray(normalized, dtype=np.float32)
            )
        inputs = next(iter(tensors.values())) if len(tensors) == 1 else tensors
        end = start + timedelta(seconds=self.window_seconds)
        return inputs, station_id, end.isoformat()
