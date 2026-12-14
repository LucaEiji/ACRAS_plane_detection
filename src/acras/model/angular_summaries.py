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
    Optional peak descriptors add position and distinct-peak dominance. DOA
    position uses cosine/sine; elevation uses a relative bin index. Flat profiles
    have zero position and dominance. These features use no neighboring times.
    """

    def __init__(
        self,
        bins: int,
        circular: bool,
        embedding_size: int = 16,
        include_peak_features: bool = False,
        peak_exclusion_bins: int = 3,
    ):
        super().__init__()
        if bins < 2 or embedding_size < 1:
            raise ValueError("Use at least two bins and a positive embedding size")
        self.bins, self.circular = bins, circular
        if not isinstance(peak_exclusion_bins, int) or peak_exclusion_bins < 0:
            raise ValueError("peak_exclusion_bins must be a nonnegative integer")
        self.include_peak_features = include_peak_features
        self.peak_exclusion_bins = peak_exclusion_bins
        positions = torch.arange(bins, dtype=torch.float32)
        self.register_buffer(
            "positions",
            positions * (2 * math.pi / bins) if circular else positions / (bins - 1),
        )
        descriptor_count = 5 if circular else 7
        if include_peak_features:
            descriptor_count += 3 if circular else 2
        self.projection = nn.Sequential(
            nn.Linear(descriptor_count, embedding_size), nn.ReLU()
        )

    def peak_descriptors(self, contrast):
        """Use local maxima; represent a flat-topped peak by its descending edge.

        Dominance is (highest - second highest) / highest in minimum-subtracted
        response units. The competitor must be a local maximum outside the
        exclusion radius. A sole peak has dominance one; equal peaks have zero.
        DOA distance wraps; elevation endpoints are eligible peaks.
        """
        if self.circular:
            left, right = contrast.roll(1, -1), contrast.roll(-1, -1)
        else:
            edge = torch.full_like(contrast[..., :1], -torch.inf)
            left = torch.cat((edge, contrast[..., :-1]), -1)
            right = torch.cat((contrast[..., 1:], edge), -1)
        maxima = (contrast >= left) & (contrast > right)
        candidates = contrast.masked_fill(~maxima, -torch.inf)
        peak_index = candidates.argmax(-1)
        peak = contrast.gather(-1, peak_index.unsqueeze(-1)).squeeze(-1)
        indices = torch.arange(self.bins, device=contrast.device)
        distance = (indices - peak_index.unsqueeze(-1)).abs()
        if self.circular:
            distance = torch.minimum(distance, self.bins - distance)
        competitors = maxima & (distance > self.peak_exclusion_bins)
        second = contrast.masked_fill(~competitors, 0).amax(-1)
        valid = contrast.amax(-1) > 0
        eps = torch.finfo(contrast.dtype).eps
        dominance = torch.where(
            valid,
            ((peak - second) / peak.clamp_min(eps)).clamp(0, 1),
            torch.zeros_like(peak),
        )
        position = self.positions[peak_index]
        if self.circular:
            return [
                torch.where(valid, position.cos(), torch.zeros_like(position)),
                torch.where(valid, position.sin(), torch.zeros_like(position)),
                dominance,
            ]
        return [torch.where(valid, position, torch.zeros_like(position)), dominance]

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
        if self.include_peak_features:
            descriptors.extend(self.peak_descriptors(contrast))
        return torch.stack(descriptors, dim=-1)

    def forward(self, profile):
        return self.projection(self.summarize(profile))
