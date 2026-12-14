"""Check angular invariance, degenerate profiles and fused-model restoration."""

import torch

from acras.checkpoints import load_checkpoint
from acras.model.angular_summaries import AngularSummaryEncoder
from acras.model.summary_cnn_gru import SummaryCNNGRU


def test_azimuth_descriptors_are_invariant_to_circular_shift():
    encoder = AngularSummaryEncoder(180, circular=True)
    profile = torch.rand(2, 30, 180)
    torch.testing.assert_close(
        encoder.summarize(profile),
        encoder.summarize(torch.roll(profile, 57, dims=-1)),
        atol=1e-6,
        rtol=1e-5,
    )


def test_flat_and_peaked_profiles_have_finite_descriptors():
    for bins, circular in [(180, True), (45, False)]:
        encoder = AngularSummaryEncoder(bins, circular=circular)
        profile = torch.zeros(1, 2, bins)
        profile[0, 1, 10] = 1
        descriptors = encoder.summarize(profile)
        assert torch.isfinite(descriptors).all()
        torch.testing.assert_close(
            descriptors[0, 0, 3], torch.tensor(0.0), atol=1e-6, rtol=0
        )
        torch.testing.assert_close(
            descriptors[0, 1, 3], torch.tensor(1.0), atol=1e-6, rtol=0
        )
        torch.testing.assert_close(descriptors[0, 0, 4], torch.tensor(1.0))
        torch.testing.assert_close(descriptors[0, 1, 4], torch.tensor(0.0))


def test_fused_model_backpropagates_and_restores(tmp_path):
    config = {"_target_": "acras.model.summary_cnn_gru.SummaryCNNGRU"}
    model = SummaryCNNGRU()
    inputs = {
        "lf": torch.randn(2, 30, 801),
        "azimuth": torch.rand(2, 30, 180),
        "elevation": torch.rand(2, 30, 45),
    }
    output = model(inputs)
    assert output.shape == (2,)
    output.sum().backward()
    for branch in (model.encoder, model.azimuth_encoder, model.elevation_encoder):
        assert any(p.grad is not None for p in branch.parameters())
    file = tmp_path / "best.pt"
    torch.save({"model_config": config, "model_state_dict": model.state_dict()}, file)
    restored, _ = load_checkpoint(file)
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(inputs), restored(inputs))
