import json
from datetime import date

import polars as pl
import pytest

from acras.constants_secret import ACRAS_STATIONS
from acras.data.aircraft_observations import (
    _add_aircraft_classification,
    _add_station_distances,
    _distance_to_station_m,
    _remove_duplicate_observations,
    prepare_aircraft_multi_days,
    prepare_aircraft_observations,
)
from acras.data.loader import load_raw_aircraft_observations


def test_extract_aircraft_observations(tmp_path):
    times = ["2026-09-16T12:00:01Z", "2026-09-16T12:00:00Z"]
    messages = [{"kind": "SONIC"}] + [
        {
            "kind": "FLIGHTS",
            "time": time,
            "flights": [{"icao24": "abc", "positionTime": time}],
        }
        for time in times
    ]
    (tmp_path / "chunk_001.jsonl").write_text(
        "\n".join(json.dumps(message) for message in messages)
    )

    result = load_raw_aircraft_observations(tmp_path)

    assert len(result) == 2
    assert result["snapshot_time"].is_sorted()
    assert result.schema["snapshot_time"] == pl.Datetime("us", "UTC")
    assert result.schema["positionTime"] == pl.Datetime("us", "UTC")


def test_distance_to_station_m():
    assert _distance_to_station_m(46, 6, 1400, False, 46, 6, 400) == pytest.approx(1000)
    assert _distance_to_station_m(46, 6, 1400, True, 46, 6, 400) == 0


def test_add_station_distances():
    station_id = 100000000
    lat, lon, altitude = ACRAS_STATIONS[station_id]["coordinates"]
    observations = pl.DataFrame(
        {
            "latitude": [lat],
            "longitude": [lon],
            "baroAltitudeM": [altitude],
            "onGround": [False],
        }
    )

    result = _add_station_distances(observations, [station_id])

    assert result[0, f"distance_to_{station_id}_m"] == 0
    assert f"distance_to_{station_id}_m" not in observations.columns


def test_duplicates_keep_last_observation():
    observations = pl.DataFrame(
        {"snapshot_time": [1, 1, 2], "icao24": ["abc"] * 3, "value": [10, 20, 30]}
    )
    result = _remove_duplicate_observations(observations)
    assert result["value"].to_list() == [20, 30]


def test_engine_classification(tmp_path):
    lookup = tmp_path / "types.json"
    lookup.write_text(json.dumps({"A320": ["Airbus A320", "L2J", "M"]}))
    observations = pl.DataFrame({"icaoTypeCode": [" a320 ", "UNLISTED", None]})

    result = _add_aircraft_classification(observations, lookup)

    assert result["engine_type"].to_list() == ["J", "-", "-"]
    assert "engine_type" not in observations.columns


def test_prepare_writes_enriched_observations(tmp_path):
    station_id = 100000000
    lat, lon, altitude = ACRAS_STATIONS[station_id]["coordinates"]
    flight = {
        "icao24": "012345",
        "icaoTypeCode": "A320",
        "positionTime": "2026-09-16T12:00:00Z",
        "latitude": lat,
        "longitude": lon,
        "baroAltitudeM": altitude,
        "onGround": False,
    }
    message = {"kind": "FLIGHTS", "time": flight["positionTime"], "flights": [flight]}
    (tmp_path / "chunk_001.jsonl").write_text(json.dumps(message) + "\n")
    lookup = tmp_path / "types.json"
    lookup.write_text(json.dumps({"A320": ["Airbus A320", "L2J", "M"]}))
    output = tmp_path / "interim" / "observations.csv"

    count = prepare_aircraft_observations(
        tmp_path, output, station_ids=[station_id], aircraft_classes_path=lookup
    )
    saved = pl.read_csv(output, schema_overrides={"icao24": pl.String})

    assert count == len(saved) == 1
    assert saved[0, "icao24"] == "012345"
    assert saved[0, "engine_type"] == "J"
    assert saved[0, f"distance_to_{station_id}_m"] == 0


def test_prepare_multiple_days_with_suffix(tmp_path):
    days = [date(2026, 9, 20), date(2026, 9, 16), date(2026, 9, 20)]
    station_id = 100000000
    lat, lon, altitude = ACRAS_STATIONS[station_id]["coordinates"]
    for day in set(days):
        folder = tmp_path / "raw" / f"acras_{day}_flights_sonic"
        folder.mkdir(parents=True)
        time = f"{day}T12:00:00Z"
        flight = {
            "icao24": "012345",
            "icaoTypeCode": "A320",
            "positionTime": time,
            "latitude": lat,
            "longitude": lon,
            "baroAltitudeM": altitude,
            "onGround": False,
        }
        message = {"kind": "FLIGHTS", "time": time, "flights": [flight]}
        (folder / "chunk_001.jsonl").write_text(json.dumps(message))
    lookup = tmp_path / "types.json"
    lookup.write_text(json.dumps({"A320": ["Airbus A320", "L2J", "M"]}))
    output = tmp_path / "interim"
    output.mkdir()
    (output / "2026-09-16.csv").write_text("old output")

    count = prepare_aircraft_multi_days(
        days,
        tmp_path / "raw",
        output,
        station_ids=[station_id],
        aircraft_classes_path=lookup,
        raw_suffix="_flights_sonic",
    )

    assert count == 2
    assert sorted(file.name for file in output.glob("*.csv")) == [
        "2026-09-16.csv",
        "2026-09-20.csv",
    ]
    for file in output.glob("*.csv"):
        saved = pl.read_csv(file, schema_overrides={"icao24": pl.String})
        assert saved["icao24"].to_list() == ["012345"]
        assert saved["engine_type"].to_list() == ["J"]
