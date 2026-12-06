"""Create normalized sliding acoustic windows in memory for inference."""

from datetime import timedelta

import numpy as np
import torch
from torch.utils.data import Dataset


class InferenceDataset(Dataset):
    """Build complete, one-second-stride windows from SONIC observations."""

    def __init__(self, observations, *, mean, std, window_seconds=30):
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
            raise ValueError("mean and std must be finite, with std > 0")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")

        self.mean = float(mean)
        self.std = float(std)
        self.window_seconds = window_seconds
        self.samples = {}
        self.windows = []

        for (station_id,), station in observations.sort("time").group_by(
            "station_id", maintain_order=True
        ):
            samples = {}
            for time, spectrum in station.select("time", "lf_spectrogram").iter_rows():
                if time is None or spectrum is None:
                    continue
                values = np.asarray(spectrum, dtype=np.float32)
                if values.shape == (801,) and np.isfinite(values).all():
                    samples[time] = values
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
        spectrum = np.stack([
            samples[start + timedelta(seconds=i)]
            for i in range(self.window_seconds)
        ])
        spectrum = (spectrum - self.mean) / self.std
        window = torch.from_numpy(np.ascontiguousarray(spectrum.T))
        end = start + timedelta(seconds=self.window_seconds)
        return window, station_id, end.isoformat()
