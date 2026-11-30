"""Convolutional binary classifier for time-by-frequency spectrograms."""

import torch
from torch import nn


class SpectrogramCNN(nn.Module):
    """Return one unnormalized aircraft-presence score per spectrogram."""

    def __init__(
        self,
        channels: tuple[int, ...] = (16, 32, 64),
        dropout: float = 0.3,
        *,
        batch_norm: bool = False,
    ):
        super().__init__()
        if not channels or any(channel <= 0 for channel in channels):
            raise ValueError("channels must contain positive integers")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        layers = []
        in_channels = 1
        for out_channels in channels:
            layers.append(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
            )
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.extend((nn.ReLU(), nn.MaxPool2d(kernel_size=2, ceil_mode=True)))
            in_channels = out_channels
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_channels, 1))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Accept tensors shaped (batch, 1, time, frequency), returning logits."""
        return self.classifier(self.features(inputs)).squeeze(1)


class SpectrogramCNNV2(SpectrogramCNN):
    """Two convolutional blocks with batch normalization before activation."""

    def __init__(self, dropout: float = 0.3):
        super().__init__((32, 64), dropout, batch_norm=True)


def build_model(
    version: str, channels: tuple[int, ...], dropout: float
) -> SpectrogramCNN:
    """Construct a model; configurable channels apply to v1 only."""
    if version == "v1":
        return SpectrogramCNN(channels, dropout)
    if version == "v2":
        return SpectrogramCNNV2(dropout)
    raise ValueError(f"Unknown CNN model {version!r}; expected v1 or v2")
