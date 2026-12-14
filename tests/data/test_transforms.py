"""Check circular DOA augmentation preserves the other modalities and time."""

import pytest
import torch

from acras.data.transforms import RandomCircularAzimuthShift


def test_azimuth_roll_uses_one_shift_for_the_whole_window():
    azimuth = torch.arange(180).repeat(30, 1) + 1000 * torch.arange(30)[:, None]
    original = azimuth.clone()
    inputs = {
        "lf": torch.zeros(30, 801),
        "azimuth": azimuth,
        "elevation": torch.zeros(30, 45),
    }
    transform = RandomCircularAzimuthShift(seed=7)
    shifted = transform(inputs)
    offset = (int(shifted["azimuth"][0].argmax()) - 179) % 180

    torch.testing.assert_close(
        shifted["azimuth"], torch.roll(azimuth, shifts=offset, dims=-1)
    )
    torch.testing.assert_close(inputs["azimuth"], original)
    assert shifted["lf"] is inputs["lf"]
    assert shifted["elevation"] is inputs["elevation"]


def test_seed_reproduces_shift_sequence_and_probability_zero_skips_it():
    inputs = {"azimuth": torch.arange(180).repeat(30, 1)}
    first = RandomCircularAzimuthShift(seed=12)
    second = RandomCircularAzimuthShift(seed=12)
    for _ in range(5):
        torch.testing.assert_close(first(inputs)["azimuth"], second(inputs)["azimuth"])

    unchanged = RandomCircularAzimuthShift(probability=0, seed=12)(inputs)
    assert unchanged["azimuth"] is inputs["azimuth"]

    single = RandomCircularAzimuthShift(seed=12)(inputs["azimuth"])
    assert single.shape == (30, 180)


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_invalid_probability_is_rejected(probability):
    with pytest.raises(ValueError, match="probability"):
        RandomCircularAzimuthShift(probability)
