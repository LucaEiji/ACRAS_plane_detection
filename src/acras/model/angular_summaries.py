"""Per-second descriptors of angular profile shape, not calibrated energy."""

import math

import torch
from torch import nn


class AngularSummaryEncoder(nn.Module):
    """Project interpretable profile descriptors to a per-second embedding.

    Input is (B, time, angular bins), potentially standardized. Shape weights
    are the nonnegative contrast above each row's minimum, normalized to sum
    to one. These describe relative response, not physical probabilities.
    A flat profile uses uniform weights and concentration zero. Mean, std,
    and peak contrast retain information about strength in input units.

    Both branches use mean, std, peak-minus-mean, concentration and normalized
    entropy. Elevation additionally uses centroid and spread on bin positions
    in [0, 1]; those positions are not asserted to be physical degrees.
    DOA concentration uses the circular resultant length without absolute angle.
    """

    def __init__(self, bins: int, circular: bool, embedding_size: int = 16):
        super().__init__()
        if bins < 2 or embedding_size < 1:
            raise ValueError("Use at least two bins and a positive embedding size")
        self.bins, self.circular = bins, circular
        positions = torch.arange(bins, dtype=torch.float32)
        self.register_buffer(
            "positions",
            positions * (2 * math.pi / bins) if circular else positions / (bins - 1),
        )
        self.projection = nn.Sequential(
            nn.Linear(5 if circular else 7, embedding_size), nn.ReLU()
        )

    def summarize(self, profile):
        if profile.ndim != 3 or profile.shape[-1] != self.bins:
            raise ValueError(f"Expected (B, time, {self.bins}) angular profile")
        contrast = profile - profile.amin(dim=-1, keepdim=True)
        mass = contrast.sum(dim=-1, keepdim=True)
        eps = torch.finfo(profile.dtype).eps
        weights = torch.where(
            mass > 0,
            contrast / mass.clamp_min(eps),
            torch.full_like(contrast, 1 / self.bins),
        )
        entropy = -(weights * weights.clamp_min(eps).log()).sum(-1) / math.log(
            self.bins
        )
        mean = profile.mean(-1)
        std = profile.std(-1, unbiased=False)
        peak_contrast = profile.amax(-1) - mean
        if self.circular:
            cosine = (weights * self.positions.cos()).sum(-1)
            sine = (weights * self.positions.sin()).sum(-1)
            concentration = torch.linalg.vector_norm(
                torch.stack((cosine, sine), dim=-1), dim=-1
            )
            concentration = torch.where(
                mass.squeeze(-1) > 0, concentration, torch.zeros_like(concentration)
            )
            descriptors = [mean, std, peak_contrast, concentration, entropy]
        else:
            centroid = (weights * self.positions).sum(-1)
            variance = (
                weights * (self.positions - centroid.unsqueeze(-1)).square()
            ).sum(-1)
            # Bounded distribution concentration complements positional spread.
            concentration = (self.bins * weights.square().sum(-1) - 1) / (self.bins - 1)
            spread = variance.clamp_min(eps).sqrt()
            descriptors = [
                mean,
                std,
                peak_contrast,
                concentration,
                entropy,
                centroid,
                spread,
            ]
        return torch.stack(descriptors, dim=-1)

    def forward(self, profile):
        return self.projection(self.summarize(profile))
