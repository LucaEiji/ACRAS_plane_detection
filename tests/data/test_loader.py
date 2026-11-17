import json

import polars as pl
import pytest

from acras.data.loader import load_raw_sonic_observations


def test_sonic_features_and_duplicates_across_batches(tmp_path):
    message = {
        "kind": "SONIC",
        "stationId": 1,
        "time": "2026-09-16T12:00:00Z",
        "lf": {"spectrogram": [-50, -60], "azimuth": [10, 20]},
        "vlf": {"elevation": [10, 20]},
    }
    updated = {**message, "lf": {"spectrogram": [-40, -30], "azimuth": [30, 40]}}
    messages = [message] * 1000 + [updated]
    (tmp_path / "chunk_001.jsonl").write_text("\n".join(map(json.dumps, messages)))

    result = load_raw_sonic_observations(
        tmp_path, ["lf_spectrogram", "lf_azimuth", "vlf_elevation"]
    )

    assert result.height == 1
    assert result["lf_spectrogram"].to_list() == [[-40.0, -30.0]]
    assert result["lf_azimuth"].to_list() == [[30.0, 40.0]]
    assert result["vlf_elevation"].to_list() == [[10.0, 20.0]]
    assert "vlf_spectrogram" not in result.columns
    assert result.schema["time"] == pl.Datetime("us", "UTC")


def test_missing_requested_band_raises(tmp_path):
    message = {
        "kind": "SONIC",
        "stationId": 1,
        "time": "2026-09-16T12:00:00Z",
        "lf": {"spectrogram": [-50, -60]},
    }
    (tmp_path / "chunk_001.jsonl").write_text(json.dumps(message))

    with pytest.raises(pl.exceptions.ColumnNotFoundError, match="vlf"):
        load_raw_sonic_observations(tmp_path, ["vlf_elevation"])


def test_no_sonic_messages_returns_typed_empty_frame(tmp_path):
    (tmp_path / "chunk_001.jsonl").write_text('{"kind": "FLIGHTS", "flights": []}\n')

    result = load_raw_sonic_observations(tmp_path)

    assert result.is_empty()
    assert result.columns == ["station_id", "time", "lf_spectrogram", "vlf_spectrogram"]
    assert result.schema["lf_spectrogram"] == pl.List(pl.Float64)


def test_unknown_feature_has_clear_error(tmp_path):
    with pytest.raises(ValueError, match="Unknown SONIC features"):
        load_raw_sonic_observations(tmp_path, ["not_a_feature"])
