"""Verify the comparison matrix, reproducibility and pooling statistics."""

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from acras.checkpoints import load_checkpoint
from acras.model.angular_cnn_encoder import AngularCNNEncoder
from acras.paths import PROJECT_ROOT

VARIANTS = [
    "angular_cnn_gru",
    "angular_cnn_temporal",
    "angular_cnn_wide",
    "angular_cnn_max",
    "angular_cnn_temporal_max",
    "angular_cnn_deep",
    "summary_cnn_gru",
]


@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_configuration_backward_repeatability_and_reload(variant, tmp_path):
    with initialize_config_dir(
        version_base=None, config_dir=str(PROJECT_ROOT / "configs")
    ):
        cfg = compose(
            config_name="train",
            overrides=[
                "experiments=angular_comparison",
                f"model={variant}",
            ],
        )
        unweighted = compose(
            config_name="train",
            overrides=[
                "experiments=angular_comparison",
                f"model={variant}",
                "training.balance_classes=false",
            ],
        )
    assert cfg.training.deterministic
    assert cfg.training.seed == 42
    assert cfg.training.learning_rate == 0.0003
    assert len(cfg.train_dates) == 25
    assert list(cfg.val_dates) == ["2026-01-17", "2026-03-23"]
    assert not cfg.training.evaluate_test
    assert not unweighted.training.balance_classes
    model_config = OmegaConf.to_container(cfg.model, resolve=True)
    inputs = {
        "lf": torch.randn(2, 30, 801),
        "azimuth": torch.randn(2, 30, 180),
        "elevation": torch.randn(2, 30, 45),
    }
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        torch.manual_seed(42)
        first = instantiate(model_config)
        first_output = first(inputs)
        first_output.sum().backward()
        torch.manual_seed(42)
        second = instantiate(model_config)
        torch.testing.assert_close(first_output, second(inputs), rtol=0, atol=0)
        for branch in (first.azimuth_encoder, first.elevation_encoder):
            assert all(p.grad is not None for p in branch.parameters())
        file = tmp_path / "best.pt"
        torch.save(
            {"model_config": model_config, "model_state_dict": first.state_dict()}, file
        )
        restored, _ = load_checkpoint(file)
        first.eval()
        with torch.no_grad():
            torch.testing.assert_close(first(inputs), restored(inputs))
    finally:
        torch.use_deterministic_algorithms(previous)


def test_mean_max_pooling_preserves_both_statistics():
    encoder = AngularCNNEncoder(
        180, True, channels=(1,), embedding_size=2, pooling="average_max"
    )
    encoder.blocks = torch.nn.Identity()
    with torch.no_grad():
        encoder.projection.weight.copy_(torch.eye(2))
        encoder.projection.bias.zero_()
    profile = torch.zeros(1, 30, 180)
    profile[..., 179] = 18
    encoded = encoder(profile)
    torch.testing.assert_close(encoded[..., 0], torch.full((1, 30), 0.1))
    torch.testing.assert_close(encoded[..., 1], torch.full((1, 30), 18.0))
    torch.testing.assert_close(encoded, encoder(profile.roll(23, -1)))


def test_unknown_pooling_is_rejected():
    with pytest.raises(ValueError, match="pooling"):
        AngularCNNEncoder(180, True, pooling="unknown")
