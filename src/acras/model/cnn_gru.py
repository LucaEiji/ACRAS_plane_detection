"""CNN–GRU classifier for 30-second LF spectrogram windows."""

import torch
from torch import nn

from acras.model.cnn_encoder import LFEncoder


class AirplaneCNNGRU(nn.Module):
    """Return one window logit from LF input shaped (B, 30 time, 801 frequency).

    The encoder produces 128 features per second. A forward GRU reads those
    30 vectors in time order; the final layer's state summarizes the window.
    """

    def __init__(
        self,
        time_bins: int = 30,
        encoder_time_kernels=(3, 3, 3),
        gru_num_layers: int = 1,
    ):
        super().__init__()
        if time_bins != 30:
            raise ValueError("AirplaneCNNGRU requires time_bins=30.")
        if (
            not isinstance(gru_num_layers, int)
            or isinstance(gru_num_layers, bool)
            or gru_num_layers < 1
        ):
            raise ValueError("gru_num_layers must be a positive integer")
        self.encoder = LFEncoder(time_kernel_sizes=encoder_time_kernels)
        self.gru = nn.GRU(
            input_size=128, hidden_size=128,
            num_layers=gru_num_layers, batch_first=True,
        )
        self.classifier = nn.Linear(128, 1)

    def forward(self, lf: torch.Tensor) -> torch.Tensor:
        features = self.encoder(lf)  # (B, 30 time, 128 features)
        _, final_state = self.gru(features)  # (num_layers, B, 128)
        return self.classifier(final_state[-1]).squeeze(-1)  # (B,)
