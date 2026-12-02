import pytest
import torch

from acras.model.cnn_encoder import LFEncoder


def test_encoder_keeps_time_and_backpropagates():
    model = LFEncoder()
    lf = torch.randn(2, 30, 801, requires_grad=True)

    first = model.block1(lf.unsqueeze(1))
    second = model.block2(first)
    third = model.block3(second)
    assert first.shape == (2, 16, 30, 200)
    assert second.shape == (2, 32, 30, 50)
    assert third.shape == (2, 64, 30, 25)

    output = model(lf)
    assert output.shape == (2, 30, 128)
    output.sum().backward()
    assert lf.grad is not None
    assert model.projection.weight.grad is not None


@pytest.mark.parametrize("shape", [(2, 801, 30), (2, 29, 801), (2, 30, 800)])
def test_encoder_rejects_wrong_layout(shape):
    with pytest.raises(ValueError, match=r"\(B, 30, 801\)"):
        LFEncoder()(torch.zeros(shape))
