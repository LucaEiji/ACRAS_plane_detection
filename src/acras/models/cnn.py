"""Convolutional binary classifier for time-by-frequency spectrograms."""

import torch
from torch import nn


class SpectrogramCNN(nn.Module):
    """Return one unnormalized aircraft-presence score per spectrogram."""

    def __init__(self, channels: tuple[int, ...] = (16, 32, 64), dropout: float = 0.3):
        super().__init__()
        if not channels or any(channel <= 0 for channel in channels):
            raise ValueError("channels must contain positive integers")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        layers = []
        in_channels = 1
        for out_channels in channels:
            layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(kernel_size=2, ceil_mode=True),
                ]
            )
            in_channels = out_channels
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_channels, 1))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Accept tensors shaped (batch, 1, time, frequency), returning logits."""
        return self.classifier(self.features(inputs)).squeeze(1)
