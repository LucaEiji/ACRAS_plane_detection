"""Learn local patterns over time and angle while retaining each second."""

import torch
from torch import nn
from torch.nn import functional as F


class AngularConvBlock(nn.Module):
    """Pad angle separately from time so only azimuth wraps around."""

    def __init__(self, in_channels, out_channels, time_kernel, angle_kernel, circular):
        super().__init__()
        self.time_padding = time_kernel // 2
        self.angle_padding = angle_kernel // 2
        self.circular = circular
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=(time_kernel, angle_kernel)
        )
        self.activation = nn.ReLU()

    def forward(self, inputs):
        p = self.angle_padding
        if p:
            left = (
                inputs[..., -p:]
                if self.circular
                else inputs[..., :1].expand(*inputs.shape[:-1], p)
            )
            right = (
                inputs[..., :p]
                if self.circular
                else inputs[..., -1:].expand(*inputs.shape[:-1], p)
            )
            x = torch.cat((left, inputs, right), dim=-1)
        else:
            x = inputs
        x = F.pad(x, (0, 0, self.time_padding, self.time_padding))
        return self.activation(self.conv(x))


class AngularCNNEncoder(nn.Module):
    """Map (B, time, angle) to (B, time, embedding_size).

    Stride stays one on both axes. Local temporal convolutions recognize moving
    responses before averaging over angle. DOA angle padding is circular;
    elevation repeats edge values. Time uses zero padding and never wraps.
    Angle averaging discards absolute DOA position while retaining local shape
    and motion patterns. Elevation pools into three ordered regions to retain
    coarse position along its noncircular axis.
    """

    def __init__(
        self,
        bins,
        circular,
        channels=(16, 32),
        time_kernel=3,
        angle_kernel=5,
        embedding_size=16,
        pooling="average",
    ):
        super().__init__()
        if bins < 2 or embedding_size < 1:
            raise ValueError("Use at least two bins and a positive embedding size")
        if not channels or any(c < 1 for c in channels):
            raise ValueError("channels must contain positive integers")
        if any(k < 1 or k % 2 == 0 for k in (time_kernel, angle_kernel)):
            raise ValueError("Use positive odd kernel sizes")
        if circular and angle_kernel // 2 > bins:
            raise ValueError("Circular padding cannot exceed the number of bins")
        self.bins = bins
        if pooling not in ("average", "average_max"):
            raise ValueError("pooling must be average or average_max")
        self.pooling = pooling
        self.pooled_bins = 1 if circular else 3
        blocks = []
        previous = 1
        for width in channels:
            blocks.append(
                AngularConvBlock(previous, width, time_kernel, angle_kernel, circular)
            )
            previous = width
        self.blocks = nn.Sequential(*blocks)
        statistics = 2 if pooling == "average_max" else 1
        self.projection = nn.Linear(
            previous * self.pooled_bins * statistics, embedding_size
        )

    def forward(self, profile: torch.Tensor):
        if profile.ndim != 3 or profile.shape[-1] != self.bins:
            raise ValueError(f"Expected (B, time, {self.bins}) angular profile")
        x = self.blocks(profile.unsqueeze(1))  # (B, channels, time, angle)
        # Explicit means avoid CUDA adaptive-pooling backward nondeterminism.
        regions = x.tensor_split(self.pooled_bins, dim=-1)
        means = torch.stack([region.mean(-1) for region in regions], dim=-1)
        if self.pooling == "average_max":
            maxima = torch.stack([region.max(-1).values for region in regions], dim=-1)
            x = torch.cat((means, maxima), dim=1)
        else:
            x = means
        x = x.permute(0, 2, 1, 3).flatten(start_dim=2)
        return self.projection(x)
