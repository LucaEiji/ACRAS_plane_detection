"""Load aircraft and acoustic observations as Polars DataFrames."""

import json
from collections.abc import Sequence
from pathlib import Path

import polars as pl


def load_aircraft_observations(input_file: Path) -> pl.DataFrame:
    """Load aircraft observations with UTC timestamps."""
    schema = {"icao24": pl.String, "engine_type": pl.String}
    observations = pl.read_csv(input_file, schema_overrides=schema)

    timestamps = pl.col("snapshot_time", "positionTime")
    timestamps = timestamps.str.to_datetime(format="%+", time_zone="UTC")

    return observations.with_columns(timestamps)


def load_stations_sonic_observations(
    raw_dir: Path,
    features: Sequence[str] = ("lf_spectrogram", "vlf_spectrogram"),
) -> pl.DataFrame:
    """Read SONIC timestamps and full LF/VLF spectrograms from completed chunks.

    Other message types are ignored. Duplicate station timestamps keep the
    last record, and the result is sorted by time.
    Each chunk is converted separately to avoid holding a day of Python lists.
    """
    chunks = sorted(raw_dir.glob("chunk_*.jsonl"))
    if not chunks:
        raise FileNotFoundError(f"No completed chunks found in {raw_dir}")

    bands = {"lf_spectrogram": "lf", "vlf_spectrogram": "vlf"}
    if set(features) - bands.keys():
        raise ValueError(f"Supported features: {list(bands)}")
    schema = {"station_id": pl.Int64, "time": pl.String}
    schema.update({feature: pl.List(pl.Float64) for feature in features})

    frames = []
    for chunk in chunks:
        rows = []
        with chunk.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                message = json.loads(line)
                if message["kind"] != "SONIC":
                    continue
                rows.append(
                    {
                        "station_id": message["stationId"],
                        "time": message["time"],
                        **{
                            feature: (message.get(bands[feature]) or {}).get(
                                "spectrogram"
                            )
                            for feature in features
                        },
                    }
                )

        if rows:
            frames.append(pl.DataFrame(rows, schema=schema))
        del rows

    observations = pl.concat(frames) if frames else pl.DataFrame(schema=schema)
    return (
        observations.with_columns(
            pl.col("time").str.to_datetime(format="%+", time_zone="UTC")
        )
        .unique(["station_id", "time"], keep="last")
        .sort("time")
    )
