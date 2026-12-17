"""Check angular boundaries, temporal alignment and multimodal restoration."""

import pytest
import torch

from acras.checkpoints import load_checkpoint
from acras.model.angular_cnn_encoder import AngularCNNEncoder, AngularConvBlock
from acras.model.angular_cnn_gru import AngularCNNGRU


def test_only_azimuth_wraps_and_time_never_wraps():
    for circular in (True, False):
        block = AngularConvBlock(1, 1, 3, 3, circular)
        with torch.no_grad():
            block.conv.weight.fill_(1)
            block.conv.bias.zero_()
        profile = torch.zeros(1, 1, 30, 180)
        profile[0, 0, 0, 0] = 1
        result = block(profile)
        assert result.shape == profile.shape
        assert result[0, 0, 0, -1].item() == (1 if circular else 0)
        assert result[0, 0, -1].sum().item() == 0


def test_azimuth_encoding_is_invariant_to_window_rotation():
    encoder = AngularCNNEncoder(180, circular=True)
    profile = torch.randn(2, 30, 180)
    encoded = encoder(profile)
    assert encoded.shape == (2, 30, 16)
    torch.testing.assert_close(encoded, encoder(torch.roll(profile, 43, -1)))


def test_model_gradients_and_checkpoint(tmp_path):
    model = AngularCNNGRU()
    inputs = {
        "lf": torch.randn(2, 30, 801),
        "azimuth": torch.randn(2, 30, 180),
        "elevation": torch.randn(2, 30, 45),
    }
    logits = model(inputs)
    assert logits.shape == (2,)
    logits.sum().backward()
    for branch in (model.encoder, model.azimuth_encoder, model.elevation_encoder):
        assert all(p.grad is not None for p in branch.parameters())
    file = tmp_path / "best.pt"
    torch.save(
        {
            "model_config": {"_target_": "acras.model.angular_cnn_gru.AngularCNNGRU"},
            "model_state_dict": model.state_dict(),
        },
        file,
    )
    restored, _ = load_checkpoint(file)
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(inputs), restored(inputs))


@pytest.mark.parametrize("kernel", [0, 2, -1])
def test_invalid_kernel_is_rejected(kernel):
    with pytest.raises(ValueError, match="kernel"):
        AngularCNNEncoder(180, circular=True, angle_kernel=kernel)
