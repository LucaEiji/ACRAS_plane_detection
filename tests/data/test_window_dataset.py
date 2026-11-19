from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from acras.data.window_dataset import (
    _add_window_features,
    _add_window_labels,
    _create_windows,
)

START = datetime(2026, 9, 16, tzinfo=UTC)


def test_features_match_only_their_station_and_window():
    windows = _create_windows(START, START + timedelta(minutes=1), [1, 2], 30)
    samples = pl.DataFrame(
        {
            "station_id": [1, 1, 1, 1, 2],
            "time": [START + timedelta(seconds=s) for s in [-1, 0, 30, 60, 0]],
            "lf_spectrogram": [[float(s)] for s in [-1, 0, 30, 60, 100]],
        }
    )
    result = _add_window_features(windows, samples, ["lf_spectrogram"])
    result = result.sort(["station_id", "window_start"])

    assert result["sample_count"].to_list() == [1, 1, 1, 0]
    assert result["lf_spectrogram"].to_list() == [[[0.0]], [[30.0]], [[100.0]], None]


@pytest.mark.parametrize(
    "seconds, interval, expected",
    [
        (23, 6, 0),
        (24, 6, 1),
        (29, 6, 1),
        (30, 6, 0),
        (19, 10, 0),
        (20, 10, 1),
        (23, 10, 1),
        (30, 10, 0),
    ],
)
def test_labels_respect_the_final_interval(seconds, interval, expected):
    windows = _create_windows(START, START + timedelta(seconds=30), [1, 2], 30)
    aircraft = pl.DataFrame(
        {
            "snapshot_time": [START + timedelta(seconds=seconds)],
            "engine_type": ["J"],
            "distance_to_1_m": [100.0],
            "distance_to_2_m": [3000.0],
        }
    )
    result = _add_window_labels(windows, aircraft, 2000, ["J"], interval)

    assert result["label"].to_list() == [expected, 0]


def test_empty_observations_keep_windows():
    windows = _create_windows(START, START + timedelta(seconds=30), [1], 30)
    samples = pl.DataFrame(
        schema={
            "station_id": pl.Int64,
            "time": pl.Datetime("us", "UTC"),
            "lf_spectrogram": pl.List(pl.Float64),
        }
    )
    result = _add_window_features(windows, samples, ["lf_spectrogram"])

    assert result["sample_count"].to_list() == [0]


@pytest.mark.parametrize("stride, counts", [(10, [1, 1, 1, 0]), (20, [1, 1])])
def test_overlapping_windows_keep_all_matching_samples_and_labels(stride, counts):
    windows = _create_windows(START, START + timedelta(minutes=1), [1], 30, stride)
    time = START + timedelta(seconds=25)
    sonic = pl.DataFrame(
        {"station_id": [1], "time": [time], "lf_spectrogram": [[1.0, 2.0]]}
    )
    aircraft = pl.DataFrame(
        {"snapshot_time": [time], "engine_type": ["J"], "distance_to_1_m": [100.0]}
    )

    features = _add_window_features(windows, sonic, ["lf_spectrogram"])
    features = features.sort("window_start")
    labels = _add_window_labels(windows, aircraft, 2000, ["J"], 6)

    assert features["sample_count"].to_list() == counts
    assert labels["label"].to_list() == [1] + [0] * (len(counts) - 1)


@pytest.mark.parametrize("stride", [0, -1])
def test_stride_must_be_positive(stride):
    with pytest.raises(ValueError, match="Stride must be positive"):
        _create_windows(START, START + timedelta(minutes=1), [1], 30, stride)
