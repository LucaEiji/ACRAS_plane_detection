import json

import pandas as pd
import pytest

from acras.constants import ACRAS_STATIONS
from acras.data.aircraft_observations import (
    _add_aircraft_classification,
    _add_station_distances,
    _distance_to_station_m,
    _extract_aircraft_observations,
    _remove_duplicate_observations,
    prepare_aircraft_observations,
)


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

    result = _extract_aircraft_observations(tmp_path)

    assert len(result) == 2
    assert result["snapshot_time"].is_monotonic_increasing
    assert str(result["snapshot_time"].dt.tz) == "UTC"
    assert str(result["positionTime"].dt.tz) == "UTC"


def test_distance_to_station_m():
    assert _distance_to_station_m(46, 6, 1400, False, 46, 6, 400) == pytest.approx(1000)
    assert _distance_to_station_m(46, 6, 1400, True, 46, 6, 400) == 0


def test_add_station_distances():
    station_id = 100000000
    lat, lon, altitude = ACRAS_STATIONS[station_id]["coordinates"]
    observations = pd.DataFrame(
        {
            "latitude": [lat],
            "longitude": [lon],
            "baroAltitudeM": [altitude],
            "onGround": [False],
        }
    )

    result = _add_station_distances(observations, [station_id])

    assert result.at[0, f"distance_to_{station_id}_m"] == 0
    assert f"distance_to_{station_id}_m" not in observations


def test_duplicates_keep_last_observation():
    observations = pd.DataFrame(
        {"snapshot_time": [1, 1, 2], "icao24": ["abc"] * 3, "value": [10, 20, 30]}
    )
    result = _remove_duplicate_observations(observations)
    assert result["value"].tolist() == [20, 30]


def test_engine_classification(tmp_path):
    lookup = tmp_path / "types.json"
    lookup.write_text(json.dumps({"A320": ["Airbus A320", "L2J", "M"]}))
    observations = pd.DataFrame({"icaoTypeCode": [" a320 ", "UNLISTED", None]})

    result = _add_aircraft_classification(observations, lookup)

    assert result["engine_type"].tolist() == ["J", "-", "-"]
    assert "engine_type" not in observations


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
    saved = pd.read_csv(output, dtype={"icao24": "string"})

    assert count == len(saved) == 1
    assert saved.at[0, "icao24"] == "012345"
    assert saved.at[0, "engine_type"] == "J"
    assert saved.at[0, f"distance_to_{station_id}_m"] == 0
