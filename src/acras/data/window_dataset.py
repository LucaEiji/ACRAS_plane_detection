"""Build station windows with full spectrograms and aircraft labels."""

from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta
from math import ceil
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl

from acras.data.loader import (
    load_aircraft_observations,
    load_raw_sonic_observations,
)


def _create_windows(
    start_time: datetime,
    end_time: datetime,
    station_ids: Sequence[int],
    window_seconds: int,
    stride: int | None = None,
) -> pl.DataFrame:
    """Create full-length windows, advancing by stride seconds each time."""
    stride = window_seconds if stride is None else stride
    if start_time.utcoffset() is None or end_time.utcoffset() is None:
        raise ValueError("Start and end times must include a timezone")
    if window_seconds <= 0 or end_time <= start_time:
        raise ValueError("Use a positive window size and an end time after the start")
    if stride <= 0:
        raise ValueError("Stride must be positive")
    if not station_ids or len(set(station_ids)) != len(station_ids):
        raise ValueError("Provide at least one station ID, without duplicates")

    start_time = start_time.astimezone(UTC)
    end_time = end_time.astimezone(UTC)
    window_size = timedelta(seconds=window_seconds)
    stride_size = timedelta(seconds=stride)

    rows = []
    for station_id in station_ids:
        start = start_time
        while start + window_size <= end_time:
            rows.append((start, station_id, start + window_size))
            start += stride_size

    schema = {
        "window_start": pl.Datetime("us", "UTC"),
        "station_id": pl.Int64,
        "window_end": pl.Datetime("us", "UTC"),
    }
    windows = pl.DataFrame(rows, schema=schema, orient="row")
    return windows.sort(["station_id", "window_start"])


def _add_window_features(
    windows: pl.DataFrame,
    stations_observations: pl.DataFrame,
    features: Sequence[str],
) -> pl.DataFrame:
    """Collect spectra in time order, without averaging, padding or interpolation.

    Missing windows keep null feature lists and a sample count of zero.
    Windows with missing samples are retained.
    """
    starts = windows["window_start"].unique().sort()
    groups = 1
    if len(starts) > 1:
        duration = windows["window_end"][0] - windows["window_start"][0]
        groups = min(len(starts), ceil(duration / (starts[1] - starts[0])))

    # Split overlapping windows into non-overlapping groups for efficient joins.
    matches = []
    observations = stations_observations.sort("time")
    for group in range(groups):
        group_starts = starts[group::groups].implode()
        group_windows = windows.filter(pl.col("window_start").is_in(group_starts))
        samples = observations.join_asof(
            group_windows.sort("window_start"),
            left_on="time",
            right_on="window_start",
            by="station_id",
            check_sortedness=False,
        )
        matches.append(samples.filter(pl.col("time") < pl.col("window_end")))
    samples = pl.concat(matches).sort("time")

    sample_times = pl.col("time").alias("sample_times")
    sample_count = pl.len().alias("sample_count")
    feature_columns = [pl.col(feature) for feature in features]

    summaries = samples.group_by(["station_id", "window_start"])
    summaries = summaries.agg(sample_times, sample_count, *feature_columns)

    result = windows.join(summaries, on=["station_id", "window_start"], how="left")
    return result.with_columns(pl.col("sample_count").fill_null(0))


def _add_window_labels(
    windows: pl.DataFrame,
    aircraft: pl.DataFrame,
    distance_thresh_m: float,
    engine_types: Sequence[str],
    label_interval_seconds: int,
) -> pl.DataFrame:
    """Label matching aircraft in the final interval; unmatched windows get 0."""
    if label_interval_seconds <= 0:
        raise ValueError("label_interval_seconds must be positive")
    aircraft = aircraft.filter(pl.col("engine_type").is_in(engine_types))
    results = []

    for station_id in windows["station_id"].unique():
        station_windows = windows.filter(pl.col("station_id") == station_id)
        aircraft_distances = pl.col(f"distance_to_{station_id}_m").cast(pl.Float64)
        aircrafts_in_range = aircraft.filter(aircraft_distances < distance_thresh_m)
        # Find the last qualifying observation before each window's end.
        observations = aircrafts_in_range.select("snapshot_time")
        observations = observations.drop_nulls().sort("snapshot_time")
        matches = station_windows.select("window_start", "window_end").sort(
            "window_end"
        )
        matches = matches.join_asof(
            observations,
            left_on="window_end",
            right_on="snapshot_time",
            allow_exact_matches=False,
        ).filter(
            pl.col("snapshot_time")
            >= pl.col("window_end") - pl.duration(seconds=label_interval_seconds),
            pl.col("snapshot_time") >= pl.col("window_start"),
        )

        starts = matches["window_start"].unique().implode()
        label = pl.col("window_start").is_in(starts).cast(pl.Int8)
        results.append(station_windows.with_columns(label.alias("label")))

    if not results:
        return windows.with_columns(pl.lit(0, dtype=pl.Int8).alias("label"))

    return pl.concat(results).sort(["station_id", "window_start"])


def create_window_dataset(
    aircraft_file: Path,
    raw_dir: Path,
    output_file: Path,
    *,
    start_time: datetime,
    end_time: datetime,
    distance_threshold_m: float,
    window_seconds: int,
    stride: int,
    features: Sequence[str],
    engine_types: Sequence[str],
    remove_incomplete_windows: bool,
    label_interval_seconds: int,
) -> int:
    """Create and save windows, optionally keeping only those with all samples.

    Completeness assumes one SONIC sample per second: a window must contain
    window_seconds samples. By default, windows with missing samples are kept.
    """
    if output_file.suffix.lower() != ".parquet":
        raise ValueError("output_file must have a .parquet extension")

    aircraft = load_aircraft_observations(aircraft_file)
    sonic = load_raw_sonic_observations(raw_dir, features)

    station_ids = sonic["station_id"].unique().sort().to_list()

    windows = _create_windows(start_time, end_time, station_ids, window_seconds, stride)
    windows = _add_window_features(windows, sonic, features)
    windows = _add_window_labels(
        windows, aircraft, distance_threshold_m, engine_types, label_interval_seconds
    )

    if remove_incomplete_windows:
        windows = windows.filter(pl.col("sample_count") == window_seconds)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    windows.write_parquet(output_file)
    return windows.height


def create_window_dataset_multi_days(
    dates: Sequence[date],
    aircraft_dir: Path,
    raw_dir: Path,
    output_dir: Path,
    *,
    timezone: str,
    window_seconds: int,
    stride: int,
    distance_threshold_m: float,
    label_interval_seconds: int,
    features: Sequence[str],
    engine_types: Sequence[str],
    remove_incomplete_windows: bool,
    raw_suffix: str = "",
) -> int:
    """Build labeled acoustic windows for the selected days.

    Process one local day at a time and save a daily Parquet in the variant folder.
    Return the total number of saved windows.
    """
    days = sorted(set(dates))
    if not days:
        raise ValueError("Provide at least one date")

    zone = ZoneInfo(timezone)
    engines = "-".join(sorted(engine_types))
    completeness = "complete" if remove_incomplete_windows else "all"
    variant = (
        f"{window_seconds}s_stride{stride}s_{engines}_"
        f"{distance_threshold_m}m_label{label_interval_seconds}s_{completeness}"
    )
    total = 0
    for day in days:
        start = datetime.combine(day, time.min, zone)
        output_file = output_dir / variant / f"{day}.parquet"
        count = create_window_dataset(
            aircraft_dir / f"{day}.csv",
            raw_dir / f"acras_{day}{raw_suffix}",
            output_file,
            start_time=start,
            end_time=start + timedelta(days=1),
            distance_threshold_m=distance_threshold_m,
            window_seconds=window_seconds,
            stride=stride,
            features=features,
            engine_types=engine_types,
            remove_incomplete_windows=remove_incomplete_windows,
            label_interval_seconds=label_interval_seconds,
        )
        print(f"{day}: saved {count:,} windows to {output_file}")
        total += count
    return total
