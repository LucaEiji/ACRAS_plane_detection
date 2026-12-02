import pytest
import torch

from acras.model.cnn_gru import AirplaneCNNGRU


@pytest.mark.parametrize("batch_size", [1, 2])
def test_cnn_gru_outputs_window_logits_and_backpropagates(batch_size):
    model = AirplaneCNNGRU()
    lf = torch.randn(batch_size, 30, 801)
    labels = torch.zeros(batch_size)

    logits = model(lf)
    assert logits.shape == (batch_size,)
    torch.nn.functional.binary_cross_entropy_with_logits(logits, labels).backward()
    assert model.encoder.projection.weight.grad is not None
    assert model.gru.weight_ih_l0.grad is not None
    assert model.classifier.weight.grad is not None


def test_cnn_gru_requires_30_time_steps():
    with pytest.raises(ValueError, match="time_bins=30"):
        AirplaneCNNGRU(time_bins=29)
    with pytest.raises(ValueError, match=r"\(B, 30, 801\)"):
        AirplaneCNNGRU()(torch.zeros(1, 29, 801))
