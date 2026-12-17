"""Check VLF sequence alignment and integration with training/checkpoints."""

import polars as pl
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from acras.checkpoints import load_checkpoint
from acras.data.sonic_feature_dataset import SonicFeatureDataset
from acras.model.cnn_encoder import VLFEncoder
from acras.paths import PROJECT_ROOT
from acras.training import train_model


def test_encoder_preserves_seconds_and_frequency_regions():
    encoder = VLFEncoder()
    spectrum = torch.randn(2, 30, 200)
    assert encoder.blocks(spectrum.unsqueeze(1)).shape == (2, 32, 30, 25)
    assert encoder(spectrum).shape == (2, 30, 32)
    with pytest.raises(ValueError, match="shape"):
        encoder(torch.randn(2, 200, 30))


@pytest.mark.parametrize(
    "overrides",
    [
        ["model.angular_time_kernel=5", "model.angular_pooling=average_max"],
        ["model.azimuth_kernel=7", "model.elevation_kernel=5"],
        ["model.angular_time_kernel=5"],
    ],
)
@pytest.mark.parametrize("experiment", ["vlf_per_second", "vlf_separate_temporal"])
def test_hydra_candidates_propagate_gradients_to_all_inputs(overrides, experiment):
    with initialize_config_dir(
        version_base=None, config_dir=str(PROJECT_ROOT / "configs")
    ):
        cfg = compose(
            config_name="train", overrides=[f"experiments={experiment}", *overrides]
        )
    model = instantiate(cfg.model)
    inputs = {
        "lf": torch.randn(2, 30, 801, requires_grad=True),
        "azimuth": torch.randn(2, 30, 180, requires_grad=True),
        "elevation": torch.randn(2, 30, 45, requires_grad=True),
        "vlf": torch.randn(2, 30, 200, requires_grad=True),
    }
    logits = model(inputs)
    assert logits.shape == (2,)
    assert model.gru.input_size == 128
    logits.sum().backward()
    assert all(x.grad is not None and x.grad.abs().sum() > 0 for x in inputs.values())
    if experiment == "vlf_separate_temporal":
        assert model.vlf_gru.input_size == 32
        assert model.vlf_gru.hidden_size == 64
        assert model.classifier[0].in_features == 192
        assert not hasattr(model, "vlf_fusion")
        assert model.vlf_gru.weight_hh_l0.grad is not None
        assert model.gru.weight_hh_l0.grad is not None


@pytest.mark.parametrize("experiment", ["vlf_per_second", "vlf_separate_temporal"])
def test_four_feature_training_and_checkpoint_reload(tmp_path, experiment):
    features = ["lf_spectrogram", "lf_azimuth", "lf_elevation", "vlf_spectrogram"]
    files = []
    for day in ["2026-01-16", "2026-01-17"]:
        file = tmp_path / f"{day}.parquet"
        data = {
            name: torch.randn(2, 30, bins).tolist()
            for name, bins in zip(features, [801, 180, 45, 200])
        }
        pl.DataFrame(
            {
                **data,
                "label": [0, 1],
                "station_id": [1, 1],
                "window_start": [f"{day}T00:00:00Z", f"{day}T00:00:30Z"],
            }
        ).write_parquet(file)
        files.append(file)
    with initialize_config_dir(
        version_base=None, config_dir=str(PROJECT_ROOT / "configs")
    ):
        cfg = compose(config_name="train", overrides=[f"experiments={experiment}"])
    output = tmp_path / "run"
    metrics = train_model(
        [files[0]],
        [files[1]],
        [],
        output,
        model_config=cfg.model,
        dataset_features=features,
        epochs=1,
        batch_size=2,
        device="cpu",
        evaluate_test=False,
    )
    assert metrics["count"] == 2
    restored, checkpoint = load_checkpoint(output / "best.pt")
    kwargs = checkpoint["dataset_kwargs"]
    assert set(kwargs["normalization"]) == set(features)
    assert "transform" not in kwargs
    dataset = SonicFeatureDataset([files[1]], **kwargs)
    inputs = {key: value.unsqueeze(0) for key, value in dataset[0][0].items()}
    with torch.no_grad():
        score = restored(inputs).sigmoid().item()
    saved = pl.read_parquet(output / "validation_predictions.parquet")
    assert score == pytest.approx(saved["score"][0], abs=1e-6)
