import json
from importlib import import_module
from unittest.mock import MagicMock

import numpy as np
import polars as pl
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from acras.data.lf_spectrogram_dataset import LfSpectrogramDataset
from acras.model.jet_detector import AirplaneCNN
from acras.paths import PROJECT_ROOT
from acras.training import classification_metrics, run_epoch, train_model


@pytest.fixture
def daily_files(tmp_path):
    files = []
    for index, day in enumerate(["2026-09-16", "2026-09-20", "2026-10-03"]):
        file = tmp_path / f"{day}.parquet"
        values = np.stack(
            [
                np.full((2, 801), index * 10, dtype=np.float32),
                np.full((2, 801), index * 10 + 2, dtype=np.float32),
            ]
        )
        pl.DataFrame(
            {"lf_spectrogram": values.tolist(), "label": [0, 1]}
        ).write_parquet(file)
        files.append(file)
    return files


def test_dataset_and_classifier_use_time_before_frequency(daily_files):
    dataset = LfSpectrogramDataset([daily_files[0]], time_bins=2)
    lf, label = dataset[1]
    assert lf.shape == (2, 801)
    assert torch.all(lf == 2)
    assert label.item() == 1

    model = AirplaneCNN(time_bins=2).eval()
    with torch.no_grad():
        batched = lf.unsqueeze(0)
        logits = model(batched)
        assert logits.shape == (1,)
        torch.testing.assert_close(logits, model(batched.unsqueeze(1)))


def test_training_saves_checkpoint_and_metrics(daily_files, tmp_path):
    output = tmp_path / "run"
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        metrics = train_model(
            [daily_files[0]],
            [daily_files[1]],
            [daily_files[2]],
            output,
            time_bins=2,
            batch_size=2,
            epochs=1,
            device="cpu",
        )
    finally:
        torch.set_num_threads(threads)

    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    assert checkpoint["mean"] == pytest.approx(1.0)  # Training data only.
    assert checkpoint["std"] == pytest.approx(1.0)
    assert checkpoint["epoch"] == 1
    assert checkpoint["model_config"] == {
        "_target_": "acras.model.jet_detector.AirplaneCNN",
        "time_bins": 2,
    }
    assert pl.read_csv(output / "history.csv").height == 1
    assert json.loads((output / "metrics.json").read_text()) == metrics
    assert sum(metrics[key] for key in ["tn", "fp", "fn", "tp"]) == 2


def test_cnn_gru_trains_and_restores_checkpoint(tmp_path):
    files = []
    for index, day in enumerate(["2026-09-16", "2026-09-20", "2026-10-03"]):
        file = tmp_path / f"{day}.parquet"
        spectra = np.stack(
            [
                np.full((30, 801), index * 10, dtype=np.float32),
                np.full((30, 801), index * 10 + 2, dtype=np.float32),
            ]
        )
        pl.DataFrame(
            {"lf_spectrogram": spectra.tolist(), "label": [0, 1]}
        ).write_parquet(file)
        files.append(file)

    output = tmp_path / "cnn_gru_run"
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        metrics = train_model(
            [files[0]],
            [files[1]],
            [files[2]],
            output,
            epochs=1,
            batch_size=2,
            device="cpu",
            model_config={"_target_": "acras.model.cnn_gru.AirplaneCNNGRU"},
        )
    finally:
        torch.set_num_threads(threads)

    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    assert checkpoint["model_class"] == "acras.model.cnn_gru.AirplaneCNNGRU"
    assert checkpoint["model_config"] == {
        "_target_": "acras.model.cnn_gru.AirplaneCNNGRU",
        "time_bins": 30,
    }
    restored = instantiate(checkpoint["model_config"])
    restored.load_state_dict(checkpoint["model_state_dict"])
    assert checkpoint["epoch"] == 1
    assert metrics["count"] == 2


def test_overlapping_splits_are_rejected(daily_files, tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        train_model(
            [daily_files[0]], [daily_files[0]], [daily_files[2]], tmp_path / "run"
        )


def test_evaluation_uses_probabilities_and_handles_one_class():
    model = torch.nn.Identity()
    loader = [(torch.tensor([-3.0, 3.0]), torch.tensor([0.0, 1.0]))]
    metrics = run_epoch(model, loader, torch.nn.BCEWithLogitsLoss(), "cpu")
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 1.0
    assert metrics["average_precision"] == 1.0
    metrics = run_epoch(
        model,
        [(torch.tensor([-3.0]), torch.tensor([0.0]))],
        torch.nn.BCEWithLogitsLoss(),
        "cpu",
    )
    assert metrics["average_precision"] is None


def test_metrics_handle_tied_predictions():
    metrics = classification_metrics([0, 1], [0.5, 0.5])
    assert metrics["average_precision"] == 0.5
    assert metrics["tp"] == metrics["fp"] == 1


def test_evaluation_does_not_update_gradients():
    model = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Flatten(start_dim=0))
    loader = [(torch.ones(2, 1), torch.tensor([0.0, 1.0]))]
    result = run_epoch(model, loader, torch.nn.BCEWithLogitsLoss(), "cpu")
    assert result["count"] == 2
    assert not model.training
    assert all(parameter.grad is None for parameter in model.parameters())


def test_script_saves_resolved_config(daily_files, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT))
    script = import_module("scripts.train")
    trainer = MagicMock(return_value={"f1": 0.5})
    monkeypatch.setattr(script, "train_model", trainer)
    with initialize_config_dir(
        version_base=None, config_dir=str(PROJECT_ROOT / "configs")
    ):
        cfg = compose(config_name="train", overrides=["model=cnn_gru"])
    cfg.dataset_dir = str(tmp_path)
    cfg.train_dates, cfg.val_dates, cfg.test_dates = [
        [file.stem] for file in daily_files
    ]
    cfg.output_dir = str(tmp_path / "run")

    script.main.__wrapped__(cfg)

    saved = OmegaConf.load(tmp_path / "run/config.yaml")
    assert saved.train_dates == [daily_files[0].stem]
    assert saved.model._target_ == "acras.model.cnn_gru.AirplaneCNNGRU"
    assert list(trainer.call_args.args[:3]) == [[file] for file in daily_files]
    assert trainer.call_args.kwargs["model_config"]._target_ == saved.model._target_
