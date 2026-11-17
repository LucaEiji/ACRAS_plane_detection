"""Prepare observation-level flight data.

Each row describes one aircraft in one FLIGHTS snapshot. Original API field
names are preserved, with snapshot_time added as a UTC timestamp.
Engine types are looked up by ICAO aircraft type code.
"""

import json
from collections.abc import Sequence
from math import dist
from pathlib import Path
from typing import Literal

import pandas as pd
from pyproj import Transformer

from acras.constants_secret import ACRAS_STATIONS

_TO_XYZ = Transformer.from_crs(
    "EPSG:4979",
    "EPSG:4978",
    always_xy=True,
)


def _extract_aircraft_observations(raw_dir: Path) -> pd.DataFrame:
    """Read FLIGHTS rows, parse both timestamps as UTC, and sort by snapshot."""
    chunks = sorted(raw_dir.glob("chunk_*.jsonl"))
    if not chunks:
        raise FileNotFoundError(f"No completed chunks found in {raw_dir}")

    rows = []

    for chunk in chunks:
        with chunk.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                message = json.loads(line)
                if message["kind"] != "FLIGHTS":
                    continue

                for flight in message["flights"]:
                    rows.append({**flight, "snapshot_time": message["time"]})

    observations = pd.DataFrame(rows)

    for column in ("snapshot_time", "positionTime"):
        observations[column] = pd.to_datetime(
            observations[column],
            format="ISO8601",
            utc=True,
        )

    return observations.sort_values("snapshot_time").reset_index(drop=True)


def _add_aircraft_classification(
    observations: pd.DataFrame,
    aircraft_classes_path: Path,
) -> pd.DataFrame:
    """Add engine_type from the last character of ICAO descriptions (e.g. L2J)."""
    with aircraft_classes_path.open(encoding="utf-8") as file:
        aircraft_types = json.load(file)
    
    result = observations.copy()
    icao_codes = result["icaoTypeCode"].astype("string").str.strip().str.upper()
    result["engine_type"] = icao_codes.map(
        lambda code: aircraft_types.get(code, ["", "---", ""])[1][-1]
    )
    return result


def _distance_to_station_m(p_lat, p_lon, p_alt, on_ground, s_lat, s_lon, s_alt):
    """Straight-line distance; heights must use the WGS84 ellipsoid."""
    if pd.notna(on_ground) and on_ground:
        p_alt = s_alt

    plane = _TO_XYZ.transform(p_lon, p_lat, p_alt)
    station = _TO_XYZ.transform(s_lon, s_lat, s_alt)

    return dist(plane, station)


def _add_station_distances(
    observations: pd.DataFrame, station_ids: Sequence[int]
) -> pd.DataFrame:
    result = observations.copy()
    planes = observations[["latitude", "longitude", "baroAltitudeM", "onGround"]].to_numpy()

    for station_id in station_ids:
        position = ACRAS_STATIONS[station_id]["coordinates"]
        result[f"distance_to_{station_id}_m"] = [
            _distance_to_station_m(plane[0], plane[1], plane[2], plane[3], *position)
            for plane in planes
        ]

    return result


def _remove_duplicate_observations(observations: pd.DataFrame) -> pd.DataFrame:
    """Keep the last observation per aircraft per snapshot."""
    result = observations.drop_duplicates(["snapshot_time", "icao24"], keep="last")
    result = result.sort_values("snapshot_time")
    return result.reset_index(drop=True)


def prepare_aircraft_observations(
    raw_dir: Path,
    output_file: Path,
    *,
    station_ids: Sequence[int],
    aircraft_classes_path: Path,
) -> int:
    """Extract, clean, classify, enrich, and save aircraft observations as CSV.

    Pass a completed daily download directory and an output path under
    data/interim. Station IDs select coordinates from ACRAS_STATIONS.
    Engine types are read from the aircraft type JSON lookup.
    Returns the number of saved observations. No window labels are assigned.

    CSV avoids an additional storage dependency. Read snapshot_time and
    positionTime as UTC datetimes and icao24 as a string when loading it.
    """
    if output_file.suffix.lower() != ".csv":
        raise ValueError("output_file must have a .csv extension")
    
    observations = _extract_aircraft_observations(raw_dir)
    observations = _remove_duplicate_observations(observations)
    observations = _add_aircraft_classification(observations, aircraft_classes_path)
    observations = _add_station_distances(observations, station_ids)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    observations.to_csv(output_file, index=False)
    return len(observations)
