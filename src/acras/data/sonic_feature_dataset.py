"""Read selected daily Parquet window features as normalized PyTorch tensors."""

from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

FEATURE_WIDTHS = {
    "lf_spectrogram": 801,
    "lf_azimuth": 180,
    "lf_elevation": 45,
    "vlf_spectrogram": 200,
}
INPUT_NAMES = {
    "lf_spectrogram": "lf",
    "lf_azimuth": "azimuth",
    "lf_elevation": "elevation",
    "vlf_spectrogram": "vlf",
}


class SonicFeatureDataset(Dataset):
    """Return a tensor for one feature or a time-aligned mapping for several.

    Time is axis 0 of each feature. Spectrograms use frequency on axis 1;
    LF azimuth and elevation use angular profile bins. VLF directional
    profiles are deliberately excluded from the supported training inputs.
    """

    def __init__(
        self,
        files: Sequence[Path],
        *,
        time_bins: int = 30,
        features: Sequence[str] = ("lf_spectrogram",),
        mean: float = 0.0,
        std: float = 1.0,
        normalization: Mapping[str, Mapping[str, float]] | None = None,
        transform: Callable | None = None,
    ):
        self.files = [Path(file) for file in files]
        if not self.files or len(set(self.files)) != len(self.files):
            raise ValueError("Provide at least one Parquet file, without duplicates")
        if time_bins <= 0:
            raise ValueError("time_bins must be positive")
        self.features = tuple(features)
        if (
            not self.features
            or len(set(self.features)) != len(self.features)
            or any(name not in FEATURE_WIDTHS for name in self.features)
        ):
            raise ValueError("Select distinct supported SONIC features")
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
            raise ValueError("mean and std must be finite, with std > 0")

        self.time_bins = time_bins
        self.transform = transform
        self.mean, self.std = float(mean), float(std)
        if normalization is None:
            normalization = {
                name: {"mean": self.mean, "std": self.std}
                for name in self.features
            }
        if set(normalization) != set(self.features):
            raise ValueError("Normalization must match selected features")
        self.normalization = {}
        for name, stats in normalization.items():
            if set(stats) != {"mean", "std"}:
                raise ValueError(f"Normalization for {name} needs mean and std")
            feature_mean, feature_std = float(stats["mean"]), float(stats["std"])
            if (
                not np.isfinite(feature_mean)
                or not np.isfinite(feature_std)
                or feature_std <= 0
            ):
                raise ValueError(f"Invalid normalization for {name}")
            self.normalization[name] = {"mean": feature_mean, "std": feature_std}
        if len(self.features) == 1:
            stats = self.normalization[self.features[0]]
            self.mean, self.std = stats["mean"], stats["std"]

        self.offsets = [0]
        for file in self.files:
            count = pl.scan_parquet(file).select(pl.len()).collect().item()
            self.offsets.append(self.offsets[-1] + count)
        self._file_index = None
        self._data = None

    def __len__(self):
        return self.offsets[-1]

    def _load_file(self, file_index):
        """Cache only selected features and labels from one daily file."""
        if file_index != self._file_index or self._data is None:
            self._data = None
            self._file_index = None
            self._data = pl.read_parquet(
                self.files[file_index], columns=[*self.features, "label"]
            )
            self._file_index = file_index
        return self._data

    def _read_window(self, file_index, row):
        values = self._load_file(file_index).row(row)
        location = f"{self.files[file_index]}: row {row}"
        arrays = {}
        for name, value in zip(self.features, values[:-1]):
            try:
                array = np.asarray(value, dtype=np.float32)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid {name} at {location}") from exc
            expected = (self.time_bins, FEATURE_WIDTHS[name])
            if array.shape != expected:
                raise ValueError(
                    f"Expected {name} shape {expected} at {location}, "
                    f"got {array.shape}"
                )
            if not np.isfinite(array).all():
                raise ValueError(f"Missing or non-finite {name} at {location}")
            arrays[name] = array
        label = values[-1]
        if label not in (0, 1):
            raise ValueError(f"Expected label 0 or 1 at {location}, got {label}")
        return arrays, label

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        file_index = bisect_right(self.offsets, index) - 1
        arrays, label = self._read_window(
            file_index, index - self.offsets[file_index]
        )
        tensors = {}
        for name, array in arrays.items():
            stats = self.normalization[name]
            normalized = (array - stats["mean"]) / stats["std"]
            tensors[INPUT_NAMES[name]] = torch.from_numpy(
                np.ascontiguousarray(normalized, dtype=np.float32)
            )
        inputs = next(iter(tensors.values())) if len(tensors) == 1 else tensors
        if self.transform is not None:
            inputs = self.transform(inputs)
        return inputs, torch.tensor(label, dtype=torch.float32)

    def fit_normalization(self):
        """Fit scalar statistics per selected feature using training windows."""
        totals = {name: [0, 0.0, 0.0] for name in self.features}
        for file_index in range(len(self.files)):
            rows = self.offsets[file_index + 1] - self.offsets[file_index]
            for row in range(rows):
                arrays, _ = self._read_window(file_index, row)
                for name, array in arrays.items():
                    count, feature_mean, squared_deviations = totals[name]
                    values = array.astype(np.float64)
                    size = values.size
                    window_mean = float(values.mean())
                    delta = window_mean - feature_mean
                    total = count + size
                    squared_deviations += (
                        float(values.var()) * size
                        + delta**2 * count * size / total
                    )
                    feature_mean += delta * size / total
                    totals[name] = [total, feature_mean, squared_deviations]

        normalization = {}
        for name, (count, feature_mean, squared_deviations) in totals.items():
            if count == 0:
                raise ValueError("Cannot fit normalization on an empty dataset")
            feature_std = float(np.sqrt(squared_deviations / count))
            if feature_std == 0:
                raise ValueError(f"Cannot normalize constant {name} values")
            normalization[name] = {"mean": feature_mean, "std": feature_std}
        self.normalization = normalization
        if len(self.features) == 1:
            stats = normalization[self.features[0]]
            self.mean, self.std = stats["mean"], stats["std"]
            return self.mean, self.std
        return normalization
