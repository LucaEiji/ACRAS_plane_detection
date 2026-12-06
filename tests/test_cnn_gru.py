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


@pytest.mark.parametrize("kernels", [(3, 3, 3), (5, 3, 3), (5, 5, 5)])
@pytest.mark.parametrize("layers", [1, 2])
def test_cnn_gru_configurations_backpropagate(kernels, layers):
    model = AirplaneCNNGRU(encoder_time_kernels=kernels, gru_num_layers=layers)
    output = model(torch.zeros(1, 30, 801))
    assert output.shape == (1,)
    output.sum().backward()
    assert model.gru.weight_ih_l0.grad is not None
    if layers == 2:
        assert model.gru.weight_ih_l1.grad is not None


def test_cnn_gru_rejects_invalid_layer_count():
    with pytest.raises(ValueError, match="gru_num_layers"):
        AirplaneCNNGRU(gru_num_layers=0)
