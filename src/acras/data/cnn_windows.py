"""Load, split and normalize the spectrogram windows used by the CNN study."""

from datetime import timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

from acras.paths import PROJECT_ROOT


def load_windows(paths, feature, timezone, *, limit_per_file=None):
    """Load nested Polars lists and retain timestamps for leakage-safe splits."""
    rows = []
    zone = ZoneInfo(timezone)
    for path in paths:
        frame = pl.read_parquet(
            path,
            columns=[feature, "label", "window_start", "window_end"],
            n_rows=limit_per_file,
        )
        for spectrum, label, start, end in frame.iter_rows():
            if (
                start is None
                or end is None
                or start.utcoffset() is None
                or end.utcoffset() is None
            ):
                raise ValueError(
                    f"Timezone-aware window timestamps are required: {path}"
                )
            if end <= start:
                raise ValueError(f"Invalid window interval in {path}")
            day = start.astimezone(zone).date()
            if (end - timedelta(microseconds=1)).astimezone(zone).date() != day:
                raise ValueError(f"Window crosses a local calendar day in {path}")
            try:
                array = np.asarray(spectrum, dtype=np.float32)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid spectrogram in {path}") from exc
            if array.ndim != 2 or not array.size or not np.isfinite(array).all():
                raise ValueError(
                    f"Expected a finite, nonempty 2D spectrogram in {path}"
                )
            if label not in (0, 1):
                raise ValueError(f"Expected binary label in {path}, got {label!r}")
            rows.append((array, int(label), start, end, day))
    if not rows:
        raise ValueError("A dataset split contains no windows")
    return rows


def validate_days(*splits):
    """Reject calendar-day overlap even if different files contain the same day."""
    seen = set()
    for rows in splits:
        days = {row[4] for row in rows}
        if seen & days:
            raise ValueError("Calendar days must not overlap between splits")
        seen.update(days)


def chronological_split(rows, validation_fraction):
    """Split one day by time and discard training windows crossing the boundary."""
    if not 0 < validation_fraction < 1 or len({row[4] for row in rows}) != 1:
        raise ValueError(
            "Single-day mode needs one calendar day and a fraction in (0, 1)"
        )
    rows = sorted(rows, key=lambda row: row[2])
    index = int(len(rows) * (1 - validation_fraction))
    if index <= 0 or index >= len(rows):
        raise ValueError("Not enough windows for chronological splitting")
    boundary = rows[index][2]
    train = [row for row in rows if row[3] <= boundary]
    validation = [row for row in rows if row[2] >= boundary]
    if not train or not validation:
        raise ValueError("Chronological split has an empty partition")
    return train, validation


def load_splits(cfg, *, limit_per_file=None):
    """Use the same split rules for training and checkpoint evaluation."""

    def load(paths):
        resolved = [(PROJECT_ROOT / str(path)).resolve() for path in paths]
        if len(resolved) != len(set(resolved)):
            raise ValueError("Duplicate paths within a split")
        return load_windows(
            resolved, cfg["feature"], cfg["timezone"], limit_per_file=limit_per_file
        )

    if cfg["mode"] == "single_day":
        if cfg["validation_files"] or cfg["test_files"]:
            raise ValueError("Single-day mode uses train_files only")
        train, validation = chronological_split(
            load(cfg["train_files"]), cfg["validation_fraction"]
        )
        return train, validation, None
    if cfg["mode"] != "multi_day":
        raise ValueError("mode must be multi_day or single_day")
    train, validation = load(cfg["train_files"]), load(cfg["validation_files"])
    test = load(cfg["test_files"]) if cfg["test_files"] else None
    validate_days(train, validation, *([test] if test else []))
    return train, validation, test


def normalization_stats(rows):
    """Compute scalar population statistics from training spectra only."""
    count = sum(row[0].size for row in rows)
    mean = sum(np.sum(row[0], dtype=np.float64) for row in rows) / count
    variance = (
        sum(np.square(row[0].astype(np.float64) - mean).sum() for row in rows) / count
    )
    std = float(np.sqrt(variance))
    return float(mean), std if std > 0 else 1.0


class WindowDataset(Dataset):
    def __init__(self, rows, mean, std, shape):
        if any(row[0].shape != shape for row in rows):
            raise ValueError("All spectrogram shapes must match")
        self.rows, self.mean, self.std = rows, mean, std

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        spectrum, label, *_ = self.rows[index]
        normalized = (spectrum - self.mean) / self.std
        return torch.from_numpy(normalized).unsqueeze(0), torch.tensor(
            label, dtype=torch.float32
        )


def load_scitas_day(path, day, timezone):
    """Load windows with their station/time metadata in original Parquet order."""
    metadata = pl.read_parquet(
        path, columns=["station_id", "window_start", "window_end", "label"]
    ).with_row_index("row_in_file")
    rows = load_windows([path], "lf_spectrogram", timezone)
    keys = metadata.select("station_id", "window_start", "window_end", "label")
    aligned = zip(keys.iter_rows(), rows, strict=True)
    if metadata.height != len(rows) or any(
        station is None
        or (label, start, end) != row[1:4]
        or row[4].isoformat() != day
        or row[0].shape != (30, 801)
        for (station, start, end, label), row in aligned
    ):
        raise ValueError(f"Unexpected window metadata or spectrogram shape: {path}")
    if metadata.select("station_id", "window_start").is_duplicated().any():
        raise ValueError(f"Duplicate station/time key: {path}")
    metadata = metadata.with_columns(
        pl.lit(day).alias("day"),
        pl.col("window_start").dt.convert_time_zone(timezone).alias("local_start"),
    ).with_columns(pl.col("local_start").dt.hour().alias("hour"))
    return rows, metadata
