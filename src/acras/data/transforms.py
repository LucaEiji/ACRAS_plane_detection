"""Training-time transformations for acoustic window inputs."""

from collections.abc import Mapping

import torch


class RandomCircularAzimuthShift:
    """Roll every second of one window by the same random azimuth offset.

    This changes the absolute direction while preserving the profile shapes
    and their relative motion over time. Training currently uses num_workers=0,
    so one seeded generator can advance across all windows and epochs.
    """

    def __init__(self, probability: float = 1.0, *, seed: int = 42):
        if not 0 <= probability <= 1:
            raise ValueError("probability must be between 0 and 1")
        self.probability = probability
        self.generator = torch.Generator().manual_seed(seed)

    def __call__(
        self, inputs: Mapping[str, torch.Tensor] | torch.Tensor
    ) -> dict[str, torch.Tensor] | torch.Tensor:
        if isinstance(inputs, torch.Tensor):
            azimuth = inputs
        else:
            if "azimuth" not in inputs:
                raise ValueError("RandomCircularAzimuthShift requires azimuth input")
            azimuth = inputs["azimuth"]
        if azimuth.ndim != 2 or azimuth.shape[-1] != 180:
            raise ValueError("azimuth must have shape (time, 180)")
        if self.probability < 1 and torch.rand(
            (), generator=self.generator
        ).item() >= self.probability:
            return inputs if isinstance(inputs, torch.Tensor) else dict(inputs)

        shift = int(torch.randint(180, (), generator=self.generator).item())
        shifted = torch.roll(azimuth, shifts=shift, dims=-1)
        return shifted if isinstance(inputs, torch.Tensor) else {
            **inputs, "azimuth": shifted
        }
