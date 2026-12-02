"""Frequency-compressing CNN encoder for LF spectrogram sequences."""

import torch
from torch import nn


class LFEncoder(nn.Module):
    """Map (batch, time, 801 frequency bins) to (batch, time, 128).

    Convolutions mix nearby times, while pooling reduces only frequency. The
    output retains one feature vector for each input time step.
    """

    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(3, 7), padding=(1, 3)),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d((1, 4)),  # 801 -> 200 frequency bins
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=(3, 5), padding=(1, 2)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((1, 4)),  # 200 -> 50
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),  # 50 -> 25
        )
        self.projection = nn.Linear(64 * 25, 128) # flattens the feature maps and ""frequency" and reduce it

    def forward(self, lf: torch.Tensor) -> torch.Tensor:
        if lf.ndim != 3 or lf.shape[1:] != (30, 801):
            raise ValueError("LF must have shape (B, 30, 801).")

        x = self.block1(lf.unsqueeze(1))  # (B, 16, 30, 200)
        x = self.block2(x)  # (B, 32, 30, 50)
        x = self.block3(x)  # (B, 64, 30, 25)
        x = x.permute(0, 2, 1, 3).flatten(start_dim=2)
        return self.projection(x)  # (B, 30, 128)
