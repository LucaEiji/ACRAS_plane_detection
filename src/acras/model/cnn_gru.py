"""CNN–GRU classifier for 30-second LF spectrogram windows."""

import torch
from torch import nn

from acras.model.cnn_encoder import LFEncoder


class AirplaneCNNGRU(nn.Module):
    """Return one window logit from LF input shaped (B, 30 time, 801 frequency).

    The encoder produces 128 features per second. A single forward GRU reads
    those 30 vectors in time order; its final state summarizes the window.
    """

    def __init__(self, time_bins: int = 30):
        super().__init__()
        if time_bins != 30:
            raise ValueError("AirplaneCNNGRU requires time_bins=30.")
        self.encoder = LFEncoder()
        self.gru = nn.GRU(input_size=128, hidden_size=128, batch_first=True)
        self.classifier = nn.Linear(128, 1)

    def forward(self, lf: torch.Tensor) -> torch.Tensor:
        features = self.encoder(lf)  # (B, 30 time, 128 features)
        _, final_state = self.gru(features)  # (1 layer, B, 128)
        return self.classifier(final_state[-1]).squeeze(-1)  # (B,)
