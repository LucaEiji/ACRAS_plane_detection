"""Synthetic checks for the CNN architectures."""

import pytest
import torch

from acras.models.cnn import build_model


@pytest.mark.parametrize(
    ("version", "channels"), [("v1", [16, 32, 64]), ("v2", [32, 64])]
)
def test_cnn_output_shape(version, channels):
    model = build_model(version, (16, 32, 64), 0.3).eval()
    convolutions = [
        layer for layer in model.modules() if isinstance(layer, torch.nn.Conv2d)
    ]
    assert [layer.out_channels for layer in convolutions] == channels
    with torch.inference_mode():
        assert model(torch.zeros(3, 1, 30, 801)).shape == (3,)


def test_v2_updates_batch_norm_and_returns_logits():
    model = build_model("v2", (16, 32, 64), 0.3)
    norms = [
        layer for layer in model.modules() if isinstance(layer, torch.nn.BatchNorm2d)
    ]
    assert [layer.num_features for layer in norms] == [32, 64]
    logits = model(torch.randn(3, 1, 6, 9))
    assert logits.shape == (3,)
    logits.sum().backward()
    for layer in norms:
        assert layer.num_batches_tracked is not None
        assert layer.num_batches_tracked.item() == 1
    with pytest.raises(ValueError, match="Unknown CNN model"):
        build_model("unknown", (16, 32, 64), 0.3)
