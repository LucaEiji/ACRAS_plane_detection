import json
from datetime import UTC, date, datetime, timedelta
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from acras.data import window_dataset_builder
from acras.data.window_dataset_builder import (
    _add_window_features,
    _add_window_labels,
    _create_windows,
    create_window_dataset_multi_days,
)

START = datetime(2026, 9, 16, tzinfo=UTC)
OPTIONS = {
    "timezone": "Europe/Zurich",
    "window_seconds": 30,
    "stride": 30,
    "distance_threshold_m": 5000,
    "label_interval_seconds": 6,
    "features": ["lf_spectrogram"],
    "engine_types": ["J"],
    "remove_incomplete_windows": True,
}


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


def test_create_multiple_daily_parquets(tmp_path):
    days = [date(2026, 9, 20), date(2026, 9, 16), date(2026, 9, 20)]
    aircraft_dir = tmp_path / "aircraft"
    aircraft_dir.mkdir()
    for day in set(days):
        start = datetime(day.year, day.month, day.day, tzinfo=ZoneInfo("Europe/Zurich"))
        start = start.astimezone(UTC)
        observation_time = start + timedelta(seconds=25)
        pl.DataFrame(
            {
                "icao24": ["012345"],
                "engine_type": ["J"],
                "snapshot_time": [observation_time],
                "positionTime": [observation_time],
                "distance_to_1_m": [100.0],
            }
        ).write_csv(aircraft_dir / f"{day}.csv")
        folder = tmp_path / "raw" / f"acras_{day}_flights_sonic"
        folder.mkdir(parents=True)
        messages = [
            {
                "kind": "SONIC",
                "stationId": 1,
                "time": (start + timedelta(seconds=second)).isoformat(),
                "lf": {"spectrogram": [-50, -60]},
            }
            for second in range(30)
        ]
        (folder / "chunk_001.jsonl").write_text("\n".join(map(json.dumps, messages)))

    output_dir = tmp_path / "processed"
    count = create_window_dataset_multi_days(
        days,
        aircraft_dir,
        tmp_path / "raw",
        output_dir,
        raw_suffix="_flights_sonic",
        **OPTIONS,
    )

    variant = output_dir / "30s_stride30s_J_5000m_label6s_complete"
    assert count == 2
    assert sorted(path.stem for path in variant.glob("*.parquet")) == [
        "2026-09-16",
        "2026-09-20",
    ]
    for path in variant.glob("*.parquet"):
        saved = pl.read_parquet(path)
        assert saved["sample_count"].to_list() == [30]
        assert saved["label"].to_list() == [1]
        assert saved["lf_spectrogram"][0].to_list() == [[-50.0, -60.0]] * 30


@pytest.mark.parametrize(
    "day, hours",
    [(date(2026, 9, 16), 24), (date(2026, 3, 29), 23), (date(2026, 10, 25), 25)],
)
def test_daily_boundaries_follow_local_timezone(day, hours, monkeypatch, tmp_path):
    create = MagicMock(return_value=0)
    monkeypatch.setattr(window_dataset_builder, "create_window_dataset", create)

    create_window_dataset_multi_days([day], tmp_path, tmp_path, tmp_path, **OPTIONS)

    start = create.call_args.kwargs["start_time"]
    end = create.call_args.kwargs["end_time"]
    assert start.hour == end.hour == 0
    assert (end.astimezone(UTC) - start.astimezone(UTC)).total_seconds() == hours * 3600
