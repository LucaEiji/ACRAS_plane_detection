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

from acras.checkpoints import load_checkpoint
from acras.data.sonic_feature_dataset import SonicFeatureDataset
from acras.model.cnn_gru import AirplaneCNNGRU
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
            {
                "lf_spectrogram": values.tolist(),
                "label": [0, 1],
                "station_id": [100000000, 100000050],
                "window_start": [f"{day}T00:00:00Z", f"{day}T00:00:30Z"],
            }
        ).write_parquet(file)
        files.append(file)
    return files


def test_dataset_and_classifier_use_time_before_frequency(daily_files):
    dataset = SonicFeatureDataset([daily_files[0]], time_bins=2)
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
            {
                "lf_spectrogram": spectra.tolist(),
                "label": [0, 1],
                "station_id": [100000000, 100000050],
                "window_start": [f"{day}T00:00:00Z", f"{day}T00:00:30Z"],
            }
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


def test_validation_only_saves_scores_without_reading_test(daily_files, tmp_path):
    output = tmp_path / "validation_run"
    missing_test = tmp_path / "absent.parquet"
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        metrics = train_model(
            [daily_files[0]],
            [daily_files[1]],
            [missing_test],
            output,
            time_bins=2,
            batch_size=2,
            epochs=1,
            device="cpu",
            evaluate_test=False,
        )
    finally:
        torch.set_num_threads(threads)
    saved = pl.read_parquet(output / "validation_predictions.parquet")
    assert saved.height == 2
    assert saved["row"].to_list() == [0, 1]
    assert saved["label"].to_list() == [0, 1]
    assert saved["day"].to_list() == [daily_files[1].stem] * 2
    assert metrics["count"] == 2
    assert json.loads((output / "validation_metrics.json").read_text()) == metrics
    assert not (output / "metrics.json").exists()


def test_checkpoint_loader_restores_parameterized_architecture(tmp_path):
    model_config = {
        "_target_": "acras.model.cnn_gru.AirplaneCNNGRU",
        "time_bins": 30,
        "encoder_time_kernels": [5, 5, 5],
        "gru_num_layers": 2,
    }
    model = AirplaneCNNGRU(encoder_time_kernels=[5, 5, 5], gru_num_layers=2)
    file = tmp_path / "best.pt"
    torch.save(
        {"model_config": model_config, "model_state_dict": model.state_dict()}, file
    )
    restored, checkpoint = load_checkpoint(file)
    assert restored.gru.num_layers == 2
    assert restored.encoder.block3[0].kernel_size == (5, 3)
    assert not restored.training
    torch.testing.assert_close(restored.gru.weight_ih_l1, model.gru.weight_ih_l1)
    assert checkpoint["model_config"] == model_config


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


def test_hydra_composes_experiment_overrides():
    with initialize_config_dir(
        version_base=None, config_dir=str(PROJECT_ROOT / "configs")
    ):
        cfg = compose(
            config_name="train",
            overrides=[
                "model=cnn_gru",
                "model.encoder_time_kernels=[5,5,5]",
                "model.gru_num_layers=2",
                "training.learning_rate=0.0003",
                "training.balance_classes=false",
                "training.evaluate_test=false",
            ],
        )
    assert cfg.model.encoder_time_kernels == [5, 5, 5]
    assert cfg.model.gru_num_layers == 2
    assert cfg.training.learning_rate == pytest.approx(0.0003)
    assert cfg.training.balance_classes is False
    assert cfg.training.evaluate_test is False


def test_final_evaluation_rejects_used_dates_and_saves_metrics(daily_files, tmp_path):
    output = tmp_path / "training_run"
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train_model(
            [daily_files[0]],
            [daily_files[1]],
            [],
            output,
            time_bins=2,
            batch_size=2,
            epochs=1,
            device="cpu",
            evaluate_test=False,
        )
        OmegaConf.save(
            OmegaConf.create(
                {
                    "train_dates": [daily_files[0].stem],
                    "val_dates": [daily_files[1].stem],
                    "dataset_dir": str(tmp_path),
                }
            ),
            output / "config.yaml",
        )
        script = import_module("scripts.evaluate")
        with initialize_config_dir(
            version_base=None, config_dir=str(PROJECT_ROOT / "configs")
        ):
            cfg = compose(config_name="evaluate")
        cfg.checkpoint = str(output / "best.pt")
        cfg.test_dates = [daily_files[1].stem]
        cfg.output_dir = str(tmp_path / "evaluation")
        with pytest.raises(ValueError, match="held-out"):
            script.main.__wrapped__(cfg)

        checkpoint_file = output / "best.pt"
        checkpoint = torch.load(checkpoint_file, weights_only=True)
        checkpoint["dataset_class"] = (
            "acras.data.lf_spectrogram_dataset.LfSpectrogramDataset"
        )
        checkpoint.pop("dataset_kwargs")
        torch.save(checkpoint, checkpoint_file)

        cfg.test_dates = [daily_files[2].stem]
        script.main.__wrapped__(cfg)
    finally:
        torch.set_num_threads(threads)
    metrics = json.loads((tmp_path / "evaluation/metrics.json").read_text())
    assert metrics["count"] == 2
    predictions = pl.read_parquet(tmp_path / "evaluation/test_predictions.parquet")
    assert predictions["label"].to_list() == [0, 1]
    assert predictions["day"].to_list() == [daily_files[2].stem] * 2
    assert "auroc" in metrics
    assert "at_threshold_0_5" in metrics


def test_final_evaluation_selects_threshold_from_validation_predictions(tmp_path):
    from acras.checkpoints import validation_f1_threshold

    file = tmp_path / "validation_predictions.parquet"
    pl.DataFrame({"label": [1, 1, 0, 0], "score": [0.9, 0.4, 0.3, 0.1]}).write_parquet(
        file
    )
    assert validation_f1_threshold(file) == pytest.approx(0.4)
