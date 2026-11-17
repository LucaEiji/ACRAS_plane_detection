"""Load aircraft and acoustic observations as Polars DataFrames."""

import json
from collections.abc import Iterator, Sequence
from itertools import islice
from pathlib import Path

import polars as pl

SONIC_FEATURES = {
    "lf_spectrogram": ("lf", "spectrogram"),
    "vlf_spectrogram": ("vlf", "spectrogram"),
    "lf_azimuth": ("lf", "azimuth"),
    "vlf_azimuth": ("vlf", "azimuth"),
    "lf_elevation": ("lf", "elevation"),
    "vlf_elevation": ("vlf", "elevation"),
}


def iter_acras_messages(raw_dir: Path, kind: str) -> Iterator[dict]:
    """Yield messages of the selected kind, one at a time."""
    chunks = sorted(raw_dir.glob("chunk_*.jsonl"))
    if not chunks:
        raise FileNotFoundError(f"No completed chunks found in {raw_dir}")

    for chunk in chunks:
        with chunk.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    message = json.loads(line)
                    if message.get("kind") == kind:
                        yield message


def load_acras_messages(raw_dir: Path, kind: str) -> pl.DataFrame:
    """Load one row per matching message, preserving nested fields unchanged."""
    messages = iter_acras_messages(raw_dir, kind)
    frames = []
    while batch := list(islice(messages, 1000)):
        frames.append(pl.from_dicts(batch, infer_schema_length=None))
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


def load_aircraft_observations(input_file: Path) -> pl.DataFrame:
    """Load aircraft observations with UTC timestamps."""
    schema = {"icao24": pl.String, "engine_type": pl.String}
    observations = pl.read_csv(input_file, schema_overrides=schema)

    timestamps = pl.col("snapshot_time", "positionTime")
    timestamps = timestamps.str.to_datetime(format="%+", time_zone="UTC")

    return observations.with_columns(timestamps)


def load_raw_sonic_observations(
    raw_dir: Path,
    features: Sequence[str] = ("lf_spectrogram", "vlf_spectrogram"),
) -> pl.DataFrame:
    """Load selected SONIC arrays with UTC timestamps."""
    unknown = set(features) - SONIC_FEATURES.keys()
    if unknown:
        raise ValueError(f"Unknown SONIC features: {sorted(unknown)}")

    observations = load_acras_messages(raw_dir, kind="SONIC")

    schema = {"station_id": pl.Int64, "time": pl.Datetime("us", "UTC")}
    schema.update({feature: pl.List(pl.Float64) for feature in features})

    if observations.is_empty():
        return pl.DataFrame(schema=schema)

    columns = []
    for feature in features:
        band, field = SONIC_FEATURES[feature]
        column = pl.col(band).struct.field(field)
        columns.append(column.cast(pl.List(pl.Float64)).alias(feature))

    timestamps = pl.col("time").str.to_datetime(format="%+", time_zone="UTC")

    observations = observations.select(
        pl.col("stationId").cast(pl.Int64).alias("station_id"),
        timestamps,
        *columns,
    )

    observations = observations.unique(["station_id", "time"], keep="last")
    return observations.sort("time")


def load_raw_aircraft_observations(raw_dir: Path) -> pl.DataFrame:
    """Load FLIGHTS messages as one row per aircraft, keeping the original fields."""
    observations = load_acras_messages(raw_dir, kind="FLIGHTS")
    observations = (
        observations.select(pl.col("time").alias("snapshot_time"), "flights")
        .explode("flights")
        .drop_nulls("flights")
        .unnest("flights")
    )
    timestamps = pl.col("snapshot_time", "positionTime").cast(pl.String)
    timestamps = timestamps.str.to_datetime(format="%+", time_zone="UTC")
    return observations.with_columns(timestamps).sort("snapshot_time")
