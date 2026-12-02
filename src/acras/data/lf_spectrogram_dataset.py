"""Read daily Parquet windows as normalized LF tensors for PyTorch."""

from bisect import bisect_right
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset


class LfSpectrogramDataset(Dataset):
    """Return (LF, label) as float32 tensors of shape (T, 801) and ().

    LF axis 0 is time (oldest to newest); axis 1 is frequency (low to high).

    Pass explicit files for each day-based split. Call fit_normalization() only
    on training data, then pass its mean and std to every split. Defaults leave
    values unchanged. No extra log transform is applied to encoded spectra.

    One daily file is cached per dataset/worker. Randomly mixing days causes
    rereads; start with num_workers=0 and batches grouped by file for efficiency.
    """

    def __init__(
        self,
        files: Sequence[Path],
        *,
        time_bins: int = 30,
        mean: float = 0.0,
        std: float = 1.0,
    ):
        self.files = [Path(file) for file in files]
        if not self.files or len(set(self.files)) != len(self.files):
            raise ValueError("Provide at least one Parquet file, without duplicates")
        if time_bins <= 0:
            raise ValueError("time_bins must be positive")
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
            raise ValueError("mean and std must be finite, with std > 0")

        self.time_bins = time_bins
        self.mean, self.std = float(mean), float(std)
        self.offsets = [0]
        for file in self.files:
            count = pl.scan_parquet(file).select(pl.len()).collect().item()
            self.offsets.append(self.offsets[-1] + count)
        self._file_index = None
        self._data = None

    def __len__(self):
        return self.offsets[-1]

    def _load_file(self, file_index):
        """Cache only the LF spectra and labels from one daily file."""
        if file_index != self._file_index or self._data is None:
            self._data = None  # Release the previous day before loading another.
            self._file_index = None
            self._data = pl.read_parquet(
                self.files[file_index], columns=["lf_spectrogram", "label"]
            )
            self._file_index = file_index
        return self._data

    def _read_window(self, file_index, row):
        """Validate a window before converting it to a training sample."""
        data = self._load_file(file_index)
        spectrum, label = data.row(row)
        location = f"{self.files[file_index]}: row {row}"
        try:
            spectrum = np.asarray(spectrum, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid LF spectrum at {location}") from exc
        if spectrum.shape != (self.time_bins, 801):
            raise ValueError(
                f"Expected LF shape ({self.time_bins}, 801) at {location}, "
                f"got {spectrum.shape}"
            )
        if not np.isfinite(spectrum).all():
            raise ValueError(f"Missing or non-finite LF values at {location}")
        if label not in (0, 1):
            raise ValueError(f"Expected label 0 or 1 at {location}, got {label}")
        return spectrum, label

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        file_index = bisect_right(self.offsets, index) - 1
        spectrum, label = self._read_window(
            file_index, index - self.offsets[file_index]
        )
        spectrum = (spectrum - self.mean) / self.std
        lf = torch.from_numpy(np.ascontiguousarray(spectrum))
        return lf, torch.tensor(label, dtype=torch.float32)

    def fit_normalization(self) -> tuple[float, float]:
        """Fit one global mean/std on raw training windows and store them."""
        count, mean, squared_deviations = 0, 0.0, 0.0
        for file_index in range(len(self.files)):
            rows = self.offsets[file_index + 1] - self.offsets[file_index]
            for row in range(rows):
                spectrum, _ = self._read_window(file_index, row)
                values = spectrum.astype(np.float64)
                size = values.size
                window_mean = float(values.mean())
                delta = window_mean - mean
                total = count + size
                squared_deviations += (
                    float(values.var()) * size + delta**2 * count * size / total
                )
                mean += delta * size / total
                count = total

        if count == 0:
            raise ValueError("Cannot fit normalization on an empty dataset")
        std = float(np.sqrt(squared_deviations / count))
        if std == 0:
            raise ValueError("Cannot normalize constant LF values")
        self.mean, self.std = mean, std
        return mean, std
