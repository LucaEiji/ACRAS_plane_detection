"""Check angular invariance, degenerate profiles and fused-model restoration."""

import pytest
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
    config = {
        "_target_": "acras.model.summary_cnn_gru.SummaryCNNGRU",
        "include_peak_features": True,
    }
    model = SummaryCNNGRU(include_peak_features=True)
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


@pytest.mark.parametrize("circular,bins", [(True, 180), (False, 45)])
def test_peak_position_and_distinct_peak_dominance(circular, bins):
    encoder = AngularSummaryEncoder(bins, circular, include_peak_features=True)
    profile = torch.zeros(1, 3, bins)
    profile[0, 0, 10] = 10
    profile[0, 0, 11] = 9  # A neighboring shoulder is not a second peak.
    profile[0, 0, 30] = 5
    profile[0, 1, 10] = profile[0, 1, 30] = 10
    features = encoder.summarize(profile)
    assert features.shape[-1] == (8 if circular else 9)
    torch.testing.assert_close(features[0, :, -1], torch.tensor([0.5, 0.0, 0.0]))
    assert torch.isfinite(features).all()
    if circular:
        angle = torch.tensor(2 * torch.pi * 10 / bins)
        torch.testing.assert_close(
            features[0, 0, -3:-1], torch.stack((angle.cos(), angle.sin()))
        )
    else:
        torch.testing.assert_close(features[0, 0, -2], torch.tensor(10 / (bins - 1)))
    assert torch.all(features[0, 2, -(3 if circular else 2) :] == 0)


def test_peak_position_rotates_while_other_descriptors_stay_invariant():
    encoder = AngularSummaryEncoder(180, True, include_peak_features=True)
    profile = torch.zeros(1, 30, 180)
    profile[..., 179] = 10
    profile[..., 0] = 9  # Same ridge across the circular seam.
    first = encoder.summarize(profile)
    second = encoder.summarize(profile.roll(2, -1))
    torch.testing.assert_close(first[..., :5], second[..., :5], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(first[..., -1], torch.ones(1, 30))
    angle = torch.tensor(2 * torch.pi / 180)
    torch.testing.assert_close(
        second[0, 0, -3:-1], torch.stack((angle.cos(), angle.sin()))
    )


def test_old_summary_checkpoint_configuration_still_loads(tmp_path):
    model = SummaryCNNGRU()
    file = tmp_path / "old.pt"
    torch.save(
        {
            "model_config": {"_target_": "acras.model.summary_cnn_gru.SummaryCNNGRU"},
            "model_state_dict": model.state_dict(),
        },
        file,
    )
    restored, _ = load_checkpoint(file)
    assert restored.azimuth_encoder.projection[0].in_features == 5
