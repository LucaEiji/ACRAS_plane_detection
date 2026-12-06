"""Small synthetic tests for replay evaluation."""

from bisect import bisect_right
from collections import Counter
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
import torch

from acras.model import replay_evaluation as evaluation


def test_interpolate_aircraft_and_label():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    observations = pl.DataFrame({
        "icao24": ["jet", "jet"],
        "snapshot_time": [start, start + timedelta(seconds=6)],
        "distance_to_1_m": [6000.0, 3000.0],
        "engine_type": ["J", "J"],
    })

    label, aircraft = evaluation.get_label(
        observations, start + timedelta(seconds=4), 1, ["J"]
    )

    assert aircraft[0]["distance_m"] == pytest.approx(4000)
    assert label == {evaluation.TRACKED: True, evaluation.OTHER: False}


def test_per_second_metrics():
    # Each key is (tracked aircraft nearby, detected, other aircraft nearby).
    counts = Counter({
        (True, True, False): 1,
        (False, True, True): 1,
        (False, False, True): 1,
        (True, False, False): 1,
    })
    metrics = evaluation._summarize(counts)

    assert [metrics[key] for key in ("tp", "fp", "tn", "fn")] == [1, 1, 1, 1]
    assert metrics["fp_with_other_aircraft"] == 1
    assert metrics["tn_with_other_aircraft"] == 1
    assert metrics["precision"] == metrics["recall"] == 0.5


def test_evaluate_streams_tolerance_and_flybys(monkeypatch):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    sonic = pl.DataFrame({
        "station_id": [1, 1],
        "time": [start, start + timedelta(seconds=1)],
        "lf_spectrogram": [[2.0] * 801, [-2.0] * 801],
    })
    monkeypatch.setattr(evaluation, "load_raw_sonic_observations", lambda *args: sonic)
    monkeypatch.setattr(evaluation, "load_aircraft_observations", lambda *args: None)
    monkeypatch.setattr(evaluation, "get_label", lambda *args, **kwargs: (
        {evaluation.TRACKED: True, evaluation.OTHER: False},
        [{"icao24": "jet", "engine_type": "J", "distance_m": 1000}],
    ))

    class Model(torch.nn.Module):
        def forward(self, windows):
            return windows[:, 0, 0]

    result = evaluation.evaluate(
        Model(), ["2026-01-01"], "cpu", ["J"],
        mean=0, std=1, window_seconds=1, gap_seconds=(0, 1),
    )

    assert result["total_windows"] == 2
    assert result["metrics"]["tp"] == 1
    assert result["tolerance_metrics"][1]["tp"] == 2
    assert result["flybys"][0]["detected_proportion"] == {0: 0.5, 1: 1.0}


def test_evaluate_labels_the_six_seconds_before_window_end(monkeypatch):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    sonic = pl.DataFrame({
        "station_id": [1, 1],
        "time": [start + timedelta(seconds=i) for i in (29, 30)],
        "lf_spectrogram": [[2.0] * 801] * 2,
    })
    monkeypatch.setattr(evaluation, "load_raw_sonic_observations", lambda *args: sonic)
    monkeypatch.setattr(evaluation, "load_aircraft_observations", lambda *args: None)

    def get_label(_observations, time, _station, **kwargs):
        # A jet at t-6 counts; one exactly at the next window end does not.
        nearby = (time - start).total_seconds() in (24, 31)
        aircraft = (
            [{"icao24": "jet", "engine_type": "J", "distance_m": 1000}]
            if nearby else []
        )
        return {evaluation.TRACKED: nearby, evaluation.OTHER: False}, aircraft

    monkeypatch.setattr(evaluation, "get_label", get_label)

    class Model(torch.nn.Module):
        def forward(self, windows):
            return windows[:, 0, 0]

    result = evaluation.evaluate(
        Model(), ["2026-01-01"], "cpu", ["J"],
        mean=0, std=1, window_seconds=1, gap_seconds=(0,),
    )
    assert result["metrics"]["tp"] == 1
    assert result["metrics"]["fp"] == 1
    assert result["flybys"][0]["start"] == start + timedelta(seconds=31)
    histogram = result["distance_histograms"]["by_tolerance"][0]
    assert sum(histogram["counts"]["tp"]) == 1
    assert histogram["unavailable"]["fp"] == 1


def test_distance_bins_count_errors_and_exclude_boundary(monkeypatch):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    seconds = [29, 39, 49, 59, 69, 79]
    sonic = pl.DataFrame({
        "station_id": [1] * len(seconds),
        "time": [start + timedelta(seconds=i) for i in seconds],
        "lf_spectrogram": [
            [score] * 801 for score in (2.0, -2.0, 2.0, -2.0, 2.0, 2.0)
        ],
    })
    monkeypatch.setattr(evaluation, "load_raw_sonic_observations", lambda *args: sonic)
    monkeypatch.setattr(evaluation, "load_aircraft_observations", lambda *args: None)
    distances = {29: 1000, 39: 2000, 49: 7000, 59: 8000, 79: 5300}

    def get_label(_observations, time, _station, **kwargs):
        distance = distances.get(int((time - start).total_seconds()))
        aircraft = (
            [{"icao24": "jet", "engine_type": "J", "distance_m": distance}]
            if distance is not None else []
        )
        return {
            evaluation.TRACKED: distance is not None and distance <= 5000,
            evaluation.OTHER: False,
        }, aircraft

    monkeypatch.setattr(evaluation, "get_label", get_label)

    class Model(torch.nn.Module):
        def forward(self, windows):
            return windows[:, 0, 0]

    result = evaluation.evaluate(
        Model(), ["2026-01-01"], "cpu", ["J"], mean=0, std=1,
        window_seconds=1, gap_seconds=(0, 2), false_positive_radius_m=5500,
    )
    distance_data = result["distance_histograms"]
    histogram = distance_data["by_tolerance"][0]
    for outcome, distance in (("tp", 1000), ("fn", 2000), ("fp", 7000), ("tn", 8000)):
        index = bisect_right(distance_data["bin_edges_m"], distance) - 1
        assert histogram["counts"][outcome][index] == 1
    assert histogram["unavailable"]["fp"] == 1
    assert result["excluded_boundary_seconds"] == 1
    assert set(distance_data["by_tolerance"]) == {0, 2}
