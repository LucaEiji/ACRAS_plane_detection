"""Synthetic checks for the CNN baseline."""

import importlib.util
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from acras.models.cnn import SpectrogramCNN, build_model

spec = importlib.util.spec_from_file_location(
    "train_cnn", Path(__file__).resolve().parents[1] / "scripts" / "train_cnn.py"
)
train_cnn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_cnn)


def test_multi_day_config_selects_matching_disjoint_splits():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        v1 = OmegaConf.to_container(
            compose(config_name="cnn", overrides=["experiment=multi_day"]),
            resolve=True,
        )
        v2 = OmegaConf.to_container(
            compose(config_name="cnn", overrides=["experiment=multi_day", "model=v2"]),
            resolve=True,
        )
    assert v1.pop("model") == "v1"
    assert v2.pop("model") == "v2"
    assert v1.pop("output_dir") != v2.pop("output_dir")
    assert v1 == v2
    train = [Path(path).stem for path in v1["train_files"]]
    validation = [Path(path).stem for path in v1["validation_files"]]
    assert train == [
        "2025-11-16", "2025-12-16", "2026-01-16", "2026-02-16", "2026-03-16",
        "2026-04-16", "2026-05-23", "2026-06-16", "2026-07-16", "2026-08-16",
        "2026-09-16", "2026-10-16",
    ]
    assert validation == ["2026-03-23", "2026-09-21"]
    assert set(train).isdisjoint(validation)
    assert v1["mode"] == "multi_day"
    assert (v1["epochs"], v1["early_stopping_patience"]) == (50, 3)
    assert v1["early_stopping_min_delta"] == 0


def test_legacy_single_day_cli_keeps_original_defaults():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(
            config_name="cnn",
            overrides=["mode=single_day", "train_files=[day.parquet]"],
        )
    assert cfg.train_files == ["day.parquet"]
    assert cfg.validation_files == cfg.test_files == []
    assert cfg.epochs == 20 and cfg.early_stopping_patience == 0
    assert cfg.output_dir == "outputs/cnn"


def test_training_stops_on_plateau_and_saves_best_weights(tmp_path, monkeypatch):
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/cnn.yaml")
    cfg.experiment = "multi_day"
    cfg.output_dir = str(tmp_path)
    cfg.device = "cpu"
    losses = iter([0.7, 0.7, 0.5, 0.5, 0.6, 0.5])
    epoch = 0

    def load_windows(paths, *_):
        spectrum = np.zeros((4, 4), dtype=np.float32)
        return [
            (spectrum, 0, None, None, date.fromisoformat(p.stem)) for p in paths
        ]

    def run_epoch(model, _loader, _loss_fn, _device, optimizer=None):
        nonlocal epoch
        if optimizer is not None:
            epoch += 1
            with torch.no_grad():
                next(model.parameters()).fill_(epoch)
            return {"loss": 1.0, "f1": 0.0}
        return {"loss": next(losses), "f1": 0.0}

    monkeypatch.setattr(train_cnn, "load_windows", load_windows)
    monkeypatch.setattr(train_cnn, "run_epoch", run_epoch)
    train_cnn.main.__wrapped__(cfg)

    checkpoint = torch.load(tmp_path / "best.pt", weights_only=True)
    assert checkpoint["epoch"] == 3
    assert checkpoint["validation_loss"] == 0.5
    assert next(iter(checkpoint["model_state_dict"].values())).eq(3).all()
    metrics = OmegaConf.load(tmp_path / "metrics.json")
    assert metrics.best_epoch == 3
    assert metrics.stopped_early
    assert epoch == metrics.epochs_ran == len(metrics.history) == 6


def test_explicit_cuda_does_not_fall_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert train_cnn.resolve_device("auto") == torch.device("cpu")
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        train_cnn.resolve_device("cuda")


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_smoke_trains_on_bounded_absolute_parquets(tmp_path, version):
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/cnn.yaml")
    cfg.device = "cpu"
    cfg.model = version
    cfg.smoke_test = True
    cfg.epochs = 1
    cfg.output_dir = str(tmp_path / "smoke" / version)
    files = []
    for day in (1, 2):
        start = datetime(2026, 1, day, tzinfo=UTC)
        starts = [start + timedelta(seconds=30 * i) for i in range(10)]
        path = tmp_path / f"day{day}.parquet"
        # The bad later labels are only safe to skip in the bounded smoke path.
        pl.DataFrame(
            {
                "lf_spectrogram": [[[float(i)] * 4] * 4 for i in range(10)],
                "label": [0, 1] * 4 + [-1, -1],
                "window_start": starts,
                "window_end": [t + timedelta(seconds=30) for t in starts],
            }
        ).write_parquet(path)
        files.append(str(path))
    cfg.train_files = files[:1]
    cfg.validation_files = files[1:]
    train_cnn.main.__wrapped__(cfg)
    best = torch.load(Path(cfg.output_dir) / "best.pt", weights_only=True)
    assert best["epoch"] == 1 and best["config"]["smoke_test"]
    assert np.isfinite(best["validation_loss"])
    with pytest.raises(ValueError, match="empty output directory"):
        train_cnn.main.__wrapped__(cfg)


def test_cnn_output_shape():
    assert SpectrogramCNN()(torch.zeros(3, 1, 30, 801)).shape == (3,)


def test_v2_updates_batch_norm_and_returns_logits():
    model = build_model("v2", (16, 32, 64), 0.3)
    norms = [
        layer for layer in model.modules() if isinstance(layer, torch.nn.BatchNorm2d)
    ]
    assert [layer.num_features for layer in norms] == [32, 64]
    logits = model(torch.randn(3, 1, 6, 9))
    assert logits.shape == (3,)
    logits.sum().backward()
    assert all(layer.num_batches_tracked.item() == 1 for layer in norms)
    with pytest.raises(ValueError, match="Unknown CNN model"):
        build_model("unknown", (16, 32, 64), 0.3)


def test_parquet_loading_normalization_and_splits(tmp_path):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    path = tmp_path / "windows.parquet"
    pl.DataFrame({
        "lf_spectrogram": [[[float(i), float(i + 1)]] for i in range(4)],
        "label": [0, 1, 0, 1],
        "window_start": [start + timedelta(minutes=i) for i in range(4)],
        "window_end": [start + timedelta(minutes=i, seconds=30) for i in range(4)],
    }).write_parquet(path)
    rows = train_cnn.load_windows([path], "lf_spectrogram", "Europe/Zurich")
    assert rows[0][0].shape == (1, 2)
    train, validation = train_cnn.chronological_split(rows, 0.5)
    assert max(row[3] for row in train) <= min(row[2] for row in validation)
    mean, std = train_cnn.normalization_stats(train)
    assert np.isclose(mean, 1.0)
    assert np.isclose(std, np.sqrt(0.5))
    normalized, _ = train_cnn.WindowDataset(validation, mean, std, (1, 2))[0]
    assert np.isclose(normalized[0, 0, 0].item(), (2.0 - mean) / std)
    with pytest.raises(ValueError, match="Calendar days must not overlap"):
        train_cnn.validate_days(train, validation)


def test_classification_metrics():
    metrics = train_cnn.classification_metrics([1, 0, 1], [1.0, 1.0, -1.0])
    assert metrics["confusion_matrix"] == [[0, 1], [1, 1]]
    assert np.isclose(metrics["pr_auc_average_precision"], 7 / 12)
    no_positive = train_cnn.classification_metrics([0], [0.0])
    assert no_positive["pr_auc_average_precision"] is None


def test_chronological_split_discards_overlapping_windows():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    spectrum = np.zeros((1, 2), dtype=np.float32)
    rows = [
        (spectrum, 0, start + timedelta(seconds=i * 10),
         start + timedelta(seconds=i * 10 + 30), start.date())
        for i in range(8)
    ]
    train, validation = train_cnn.chronological_split(rows, 0.5)
    assert max(row[3] for row in train) <= min(row[2] for row in validation)
    assert len(train) + len(validation) < len(rows)
