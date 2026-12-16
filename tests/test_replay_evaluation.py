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
    observations = pl.DataFrame(
        {
            "icao24": ["jet", "jet"],
            "snapshot_time": [start, start + timedelta(seconds=6)],
            "distance_to_1_m": [6000.0, 3000.0],
            "engine_type": ["J", "J"],
        }
    )

    label, aircraft = evaluation.get_label(
        observations, start + timedelta(seconds=4), 1, ["J"]
    )

    assert aircraft[0]["distance_m"] == pytest.approx(4000)
    assert label == {evaluation.TRACKED: True, evaluation.OTHER: False}


def test_per_second_metrics():
    # Each key is (tracked aircraft nearby, detected, other aircraft nearby).
    counts = Counter(
        {
            (True, True, False): 1,
            (False, True, True): 1,
            (False, False, True): 1,
            (True, False, False): 1,
        }
    )
    metrics = evaluation._summarize(counts)

    assert [metrics[key] for key in ("tp", "fp", "tn", "fn")] == [1, 1, 1, 1]
    assert metrics["fp_with_other_aircraft"] == 1
    assert metrics["tn_with_other_aircraft"] == 1
    assert metrics["precision"] == metrics["recall"] == 0.5


def test_evaluate_streams_tolerance_and_flybys(monkeypatch):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    sonic = pl.DataFrame(
        {
            "station_id": [1, 1],
            "time": [start, start + timedelta(seconds=1)],
            "lf_spectrogram": [[2.0] * 801, [-2.0] * 801],
        }
    )
    monkeypatch.setattr(evaluation, "load_raw_sonic_observations", lambda *args: sonic)
    monkeypatch.setattr(evaluation, "load_aircraft_observations", lambda *args: None)
    monkeypatch.setattr(
        evaluation,
        "get_label",
        lambda *args, **kwargs: (
            {evaluation.TRACKED: True, evaluation.OTHER: False},
            [{"icao24": "jet", "engine_type": "J", "distance_m": 1000}],
        ),
    )

    class Model(torch.nn.Module):
        def forward(self, windows):
            return windows[:, 0, 0]

    result = evaluation.evaluate(
        Model(),
        ["2026-01-01"],
        "cpu",
        ["J"],
        mean=0,
        std=1,
        window_seconds=1,
        gap_seconds=(0, 1),
    )

    assert result["total_windows"] == 2
    assert result["metrics"]["tp"] == 1
    assert result["tolerance_metrics"][1]["tp"] == 2
    assert result["flybys"][0]["detected_proportion"] == {0: 0.5, 1: 1.0}


def test_evaluate_labels_the_six_seconds_before_window_end(monkeypatch):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    sonic = pl.DataFrame(
        {
            "station_id": [1, 1],
            "time": [start + timedelta(seconds=i) for i in (29, 30)],
            "lf_spectrogram": [[2.0] * 801] * 2,
        }
    )
    monkeypatch.setattr(evaluation, "load_raw_sonic_observations", lambda *args: sonic)
    monkeypatch.setattr(evaluation, "load_aircraft_observations", lambda *args: None)

    def get_label(_observations, time, _station, **kwargs):
        # A jet at t-6 counts; one exactly at the next window end does not.
        nearby = (time - start).total_seconds() in (24, 31)
        aircraft = (
            [{"icao24": "jet", "engine_type": "J", "distance_m": 1000}]
            if nearby
            else []
        )
        return {evaluation.TRACKED: nearby, evaluation.OTHER: False}, aircraft

    monkeypatch.setattr(evaluation, "get_label", get_label)

    class Model(torch.nn.Module):
        def forward(self, windows):
            return windows[:, 0, 0]

    result = evaluation.evaluate(
        Model(),
        ["2026-01-01"],
        "cpu",
        ["J"],
        mean=0,
        std=1,
        window_seconds=1,
        gap_seconds=(0,),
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
    sonic = pl.DataFrame(
        {
            "station_id": [1] * len(seconds),
            "time": [start + timedelta(seconds=i) for i in seconds],
            "lf_spectrogram": [
                [score] * 801 for score in (2.0, -2.0, 2.0, -2.0, 2.0, 2.0)
            ],
        }
    )
    monkeypatch.setattr(evaluation, "load_raw_sonic_observations", lambda *args: sonic)
    monkeypatch.setattr(evaluation, "load_aircraft_observations", lambda *args: None)
    distances = {29: 1000, 39: 2000, 49: 7000, 59: 8000, 79: 5300}

    def get_label(_observations, time, _station, **kwargs):
        distance = distances.get(int((time - start).total_seconds()))
        aircraft = (
            [{"icao24": "jet", "engine_type": "J", "distance_m": distance}]
            if distance is not None
            else []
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
        Model(),
        ["2026-01-01"],
        "cpu",
        ["J"],
        mean=0,
        std=1,
        window_seconds=1,
        gap_seconds=(0, 2),
        false_positive_radius_m=5500,
    )
    distance_data = result["distance_histograms"]
    histogram = distance_data["by_tolerance"][0]
    for outcome, distance in (("tp", 1000), ("fn", 2000), ("fp", 7000), ("tn", 8000)):
        index = bisect_right(distance_data["bin_edges_m"], distance) - 1
        assert histogram["counts"][outcome][index] == 1
    assert histogram["unavailable"]["fp"] == 1
    assert result["excluded_boundary_seconds"] == 1
    assert set(distance_data["by_tolerance"]) == {0, 2}


def test_multimodal_windows_preserve_time_alignment_and_checkpoint_normalization():
    from acras.data.inference_dataset import InferenceDataset
    from acras.data.sonic_feature_dataset import FEATURE_WIDTHS, INPUT_NAMES

    start = datetime(2026, 1, 1, tzinfo=UTC)
    features = tuple(FEATURE_WIDTHS)
    normalization = {name: {"mean": 2.0, "std": 2.0} for name in features}
    data = {
        "station_id": [1] * 32,
        "time": [start + timedelta(seconds=i) for i in range(32)],
        **{
            name: [[float(i)] * width for i in range(32)]
            for name, width in FEATURE_WIDTHS.items()
        },
    }
    dataset = InferenceDataset(
        pl.DataFrame(data), features=features, normalization=normalization
    )
    assert len(dataset) == 3
    inputs, station, end = dataset[1]
    assert station == 1
    assert datetime.fromisoformat(end) == start + timedelta(seconds=31)
    for name, width in FEATURE_WIDTHS.items():
        tensor = inputs[INPUT_NAMES[name]]
        assert tensor.shape == (30, width)
        torch.testing.assert_close(tensor[:, 0], (torch.arange(1, 31) - 2) / 2)

    # One missing modality invalidates the entire aligned second, not just its branch.
    data["lf_elevation"][15] = None
    incomplete = InferenceDataset(
        pl.DataFrame(data), features=features, normalization=normalization
    )
    assert len(incomplete) == 0


def test_multimodal_replay_exports_raw_scores_and_boundary_labels(
    monkeypatch, tmp_path
):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    sonic = pl.DataFrame(
        {
            "station_id": [1, 1],
            "time": [start, start + timedelta(seconds=1)],
            "lf_spectrogram": [[2.0] * 801, [-2.0] * 801],
            "vlf_spectrogram": [[4.0] * 200, [4.0] * 200],
        }
    )
    requested = []

    def load_sonic(path, features):
        requested.extend(features)
        return sonic

    monkeypatch.setattr(evaluation, "load_raw_sonic_observations", load_sonic)
    monkeypatch.setattr(evaluation, "load_aircraft_observations", lambda *args: None)
    monkeypatch.setattr(
        evaluation,
        "get_label",
        lambda *args, **kwargs: (
            {evaluation.TRACKED: False, evaluation.OTHER: False},
            [{"icao24": "jet", "engine_type": "J", "distance_m": 5300}],
        ),
    )

    class Model(torch.nn.Module):
        def forward(self, inputs):
            assert inputs["vlf"].shape == (2, 1, 200)
            return inputs["lf"][:, 0, 0] + inputs["vlf"][:, 0, 0]

    result = evaluation.evaluate(
        Model(),
        ["2026-01-01"],
        "cpu",
        ["J"],
        window_seconds=1,
        features=("lf_spectrogram", "vlf_spectrogram"),
        normalization={
            "lf_spectrogram": {"mean": 0, "std": 1},
            "vlf_spectrogram": {"mean": 4, "std": 2},
        },
        predictions_dir=tmp_path / "predictions",
        false_positive_radius_m=5500,
    )
    assert requested == ["lf_spectrogram", "vlf_spectrogram"]
    assert result["total_windows"] == result["excluded_boundary_seconds"] == 2
    predictions = pl.read_parquet(tmp_path / "predictions/2026-01-01.parquet")
    assert predictions["score"].to_list() == pytest.approx(
        torch.tensor([2.0, -2.0]).sigmoid().tolist()
    )
    assert predictions["label"].to_list() == [0, 0]
    assert predictions["excluded_boundary"].to_list() == [True, True]
    assert predictions["window_end"][0] == start + timedelta(seconds=1)


@pytest.mark.parametrize(
    "model_class,features",
    [
        (
            "acras.model.angular_cnn_gru.AngularCNNGRU",
            ("lf_spectrogram", "lf_azimuth", "lf_elevation"),
        ),
        (
            "acras.model.vlf_cnn_gru.VLFCNNGRU",
            ("lf_spectrogram", "lf_azimuth", "lf_elevation", "vlf_spectrogram"),
        ),
        (
            "acras.model.vlf_cnn_gru.VLFSeparateGRU",
            ("lf_spectrogram", "lf_azimuth", "lf_elevation", "vlf_spectrogram"),
        ),
    ],
)
def test_replay_entrypoint_restores_multimodal_checkpoint(
    model_class,
    features,
    monkeypatch,
    tmp_path,
):
    import json
    from importlib import import_module

    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from acras.data.sonic_feature_dataset import FEATURE_WIDTHS, INPUT_NAMES

    script = import_module("scripts.evaluate_replay")
    monkeypatch.setattr(script, "PROJECT_ROOT", tmp_path)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    sonic = pl.DataFrame(
        {
            "station_id": [1] * 31,
            "time": [start + timedelta(seconds=i) for i in range(31)],
            **{
                name: [[float(i)] * FEATURE_WIDTHS[name] for i in range(31)]
                for name in features
            },
        }
    )
    monkeypatch.setattr(evaluation, "load_raw_sonic_observations", lambda *args: sonic)
    monkeypatch.setattr(evaluation, "load_aircraft_observations", lambda *args: None)
    monkeypatch.setattr(
        evaluation,
        "get_label",
        lambda *args, **kwargs: (
            {evaluation.TRACKED: False, evaluation.OTHER: False},
            [],
        ),
    )
    model_config = {"_target_": model_class, "angular_time_kernel": 5}
    model = instantiate(model_config).eval()
    normalization = {name: {"mean": 3.0, "std": 2.0} for name in features}
    torch.save(
        {
            "model_config": model_config,
            "model_state_dict": model.state_dict(),
            "time_bins": 30,
            "threshold": 0.5,
            "dataset_kwargs": {"features": features, "normalization": normalization},
        },
        tmp_path / "best.pt",
    )
    pl.DataFrame({"label": [0, 1], "score": [0.1, 0.7]}).write_parquet(
        tmp_path / "validation_predictions.parquet"
    )
    cfg = OmegaConf.create(
        {
            "device": "cpu",
            "checkpoint": "best.pt",
            "threshold": None,
            "threshold_source": "validation_f1",
            "eval_days": ["2026-01-01"],
            "engines_to_track": ["J"],
            "output_dir": "evaluation",
            "save_predictions": True,
            "save_plots": False,
            "raw_dir": "raw",
            "aircraft_dir": "aircraft",
            "raw_suffix": "",
            "batch_size": 2,
            "radius_m": 5000,
            "false_positive_radius_m": None,
            "gap_seconds": [0, 1, 2],
        }
    )
    script.main.__wrapped__(cfg)
    result = json.loads((tmp_path / "evaluation/results.json").read_text())
    assert result["total_windows"] == 2
    assert OmegaConf.load(tmp_path / "evaluation/config.yaml").threshold == 0.7
    predictions = pl.read_parquet(
        tmp_path / "evaluation/predictions/2026-01-01.parquet"
    )
    inputs = {
        INPUT_NAMES[name]: torch.stack(
            [
                ((torch.arange(offset, offset + 30).float() - 3) / 2)
                .unsqueeze(-1)
                .expand(30, FEATURE_WIDTHS[name])
                for offset in (0, 1)
            ]
        )
        for name in features
    }
    with torch.inference_mode():
        expected = model(inputs).sigmoid().tolist()
    assert predictions["score"].to_list() == pytest.approx(expected)
