"""Frequency-compressing CNN encoders for LF and VLF spectrogram sequences."""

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


class VLFEncoder(nn.Module):
    """Map (B, 30 time, 200 frequency) to (B, 30 time, embedding_size).

    Three Conv/BatchNorm/ReLU blocks follow the LF encoder's convention.
    Pooling reduces frequency by 2 per block (200 -> 100 -> 50 -> 25),
    preserving more of the finer VLF frequency grid. Time is never pooled.
    The final projection retains coarse frequency positions before compression.
    """

    def __init__(
        self,
        channels=(16, 32, 32),
        time_kernels=(3, 3, 3),
        frequency_kernels=(7, 5, 3),
        embedding_size=32,
    ):
        super().__init__()
        for name, values in (
            ("channels", channels),
            ("time_kernels", time_kernels),
            ("frequency_kernels", frequency_kernels),
        ):
            if (
                not isinstance(values, Sequence)
                or len(values) != 3
                or any(
                    not isinstance(v, int) or isinstance(v, bool) or v < 1
                    for v in values
                )
            ):
                raise ValueError(f"{name} must contain three positive integers")
        if any(k % 2 == 0 for k in (*time_kernels, *frequency_kernels)):
            raise ValueError("Use odd convolution kernel sizes")
        if (
            not isinstance(embedding_size, int)
            or isinstance(embedding_size, bool)
            or embedding_size < 1
        ):
            raise ValueError("embedding_size must be a positive integer")
        self.embedding_size = embedding_size
        blocks = []
        previous = 1
        for width, time_kernel, frequency_kernel in zip(
            channels, time_kernels, frequency_kernels
        ):
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(
                        previous,
                        width,
                        (time_kernel, frequency_kernel),
                        padding=(time_kernel // 2, frequency_kernel // 2),
                    ),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                    nn.MaxPool2d((1, 2)),
                )
            )
            previous = width
        self.blocks = nn.Sequential(*blocks)
        self.projection = nn.Linear(channels[-1] * 25, embedding_size)

    def forward(self, vlf: torch.Tensor):
        if vlf.ndim != 3 or vlf.shape[1:] != (30, 200):
            raise ValueError("VLF must have shape (B, 30, 200)")
        x = self.blocks(vlf.unsqueeze(1))  # (B, channels, time, frequency)
        x = x.permute(0, 2, 1, 3).flatten(start_dim=2)
        return self.projection(x)
