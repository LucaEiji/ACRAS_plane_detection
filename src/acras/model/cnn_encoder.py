"""Frequency-compressing CNN encoder for LF spectrogram sequences."""

from collections.abc import Sequence

import torch
from torch import nn


class LFEncoder(nn.Module):
    """Map (batch, time, 801 frequency bins) to (batch, time, 128).

    Convolutions mix nearby times, while pooling reduces only frequency. The
    output retains one feature vector for each input time step.
    Time kernels are configurable; frequency kernels remain 7, 5, and 3.
    """

    def __init__(self, time_kernel_sizes=(3, 3, 3)):
        super().__init__()
        if (
            not isinstance(time_kernel_sizes, Sequence)
            or isinstance(time_kernel_sizes, (str, bytes))
            or len(time_kernel_sizes) != 3
            or any(
                not isinstance(size, int)
                or isinstance(size, bool)
                or size <= 0
                or size % 2 == 0
                for size in time_kernel_sizes
            )
        ):
            raise ValueError(
                "time_kernel_sizes must contain three positive odd integers"
            )
        t1, t2, t3 = time_kernel_sizes
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(t1, 7), padding=(t1 // 2, 3)),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d((1, 4)),  # 801 -> 200 frequency bins
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=(t2, 5), padding=(t2 // 2, 2)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((1, 4)),  # 200 -> 50
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(t3, 3), padding=(t3 // 2, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),  # 50 -> 25
        )
        self.projection = nn.Linear(64 * 25, 128)

    def forward(self, lf: torch.Tensor) -> torch.Tensor:
        if lf.ndim != 3 or lf.shape[1:] != (30, 801):
            raise ValueError("LF must have shape (B, 30, 801).")

        x = self.block1(lf.unsqueeze(1))  # (B, 16, 30, 200)
        x = self.block2(x)  # (B, 32, 30, 50)
        x = self.block3(x)  # (B, 64, 30, 25)
        x = x.permute(0, 2, 1, 3).flatten(start_dim=2)
        return self.projection(x)  # (B, 30, 128)
