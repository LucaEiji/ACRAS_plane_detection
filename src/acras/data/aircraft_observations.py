"""Prepare observation-level flight data.

Each row describes one aircraft in one FLIGHTS snapshot. Original API field
names are preserved, with snapshot_time added as a UTC timestamp.
Engine types are looked up by ICAO aircraft type code.
"""

import json
from collections.abc import Sequence
from datetime import date
from math import dist
from pathlib import Path

import polars as pl
from pyproj import Transformer

from acras.constants_secret import ACRAS_STATIONS
from acras.data.loader import load_raw_aircraft_observations

_TO_XYZ = Transformer.from_crs(
    "EPSG:4979",
    "EPSG:4978",
    always_xy=True,
)


def _add_aircraft_classification(
    observations: pl.DataFrame,
    aircraft_classes_path: Path,
) -> pl.DataFrame:
    """Add engine_type from the last character of ICAO descriptions (e.g. L2J)."""
    with aircraft_classes_path.open(encoding="utf-8") as file:
        aircraft_types = json.load(file)
    engine_types = {code: details[1][-1] for code, details in aircraft_types.items()}
    icao_codes = (
        pl.col("icaoTypeCode").cast(pl.String).str.strip_chars().str.to_uppercase()
    )
    return observations.with_columns(
        icao_codes.replace_strict(engine_types, default="-").alias("engine_type")
    )


def _distance_to_station_m(p_lat, p_lon, p_alt, on_ground, s_lat, s_lon, s_alt):
    """Straight-line distance; heights must use the WGS84 ellipsoid."""
    if on_ground is True:
        p_alt = s_alt
    if p_lat is None or p_lon is None or p_alt is None:
        return None

    plane = _TO_XYZ.transform(p_lon, p_lat, p_alt)
    station = _TO_XYZ.transform(s_lon, s_lat, s_alt)

    return dist(plane, station)


def _add_station_distances(
    observations: pl.DataFrame, station_ids: Sequence[int]
) -> pl.DataFrame:
    result = observations
    planes = observations.select("latitude", "longitude", "baroAltitudeM", "onGround")

    for station_id in station_ids:
        position = ACRAS_STATIONS[station_id]["coordinates"]
        distances = [
            _distance_to_station_m(lat, lon, altitude, on_ground, *position)
            for lat, lon, altitude, on_ground in planes.iter_rows()
        ]
        result = result.with_columns(
            pl.Series(f"distance_to_{station_id}_m", distances, dtype=pl.Float64)
        )

    return result


def _remove_duplicate_observations(observations: pl.DataFrame) -> pl.DataFrame:
    """Keep the last observation per aircraft per snapshot."""
    return observations.unique(
        ["snapshot_time", "icao24"], keep="last", maintain_order=True
    ).sort("snapshot_time", maintain_order=True)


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

    observations = load_raw_aircraft_observations(raw_dir)
    observations = _remove_duplicate_observations(observations)
    observations = _add_aircraft_classification(observations, aircraft_classes_path)
    observations = _add_station_distances(observations, station_ids)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    observations.write_csv(output_file)
    return observations.height


def prepare_aircraft_multi_days(
    dates: Sequence[date],
    raw_dir: Path,
    output_dir: Path,
    *,
    station_ids: Sequence[int],
    aircraft_classes_path: Path,
    raw_suffix: str = "",
) -> int:
    """Prepare unique days sequentially and return the total observation count."""
    days = sorted(set(dates))
    if not days:
        raise ValueError("Provide at least one date")

    total = 0
    for day in days:
        output_file = output_dir / f"{day}.csv"
        count = prepare_aircraft_observations(
            raw_dir / f"acras_{day}{raw_suffix}",
            output_file,
            station_ids=station_ids,
            aircraft_classes_path=aircraft_classes_path,
        )
        print(f"{day}: saved {count:,} observations to {output_file}")
        total += count
    return total
