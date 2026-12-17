"""CNN–GRU classifier for 30-second LF spectrogram windows."""

import torch
from torch import nn

from acras.model.cnn_encoder import LFEncoder


class TemporalWindowClassifier(nn.Module):
    """Shared GRU and final-state classifier; parameter names stay stable."""

    def __init__(self, gru_num_layers=1, encoder=None):
        super().__init__()
        if encoder is not None:
            self.encoder = encoder
        self._initialize_temporal_layers(gru_num_layers)

    def _initialize_temporal_layers(self, gru_num_layers):
        if (
            not isinstance(gru_num_layers, int)
            or isinstance(gru_num_layers, bool)
            or gru_num_layers < 1
        ):
            raise ValueError("gru_num_layers must be a positive integer")
        self.gru = nn.GRU(
            input_size=128, hidden_size=128,
            num_layers=gru_num_layers, batch_first=True,
        )
        self.classifier = nn.Linear(128, 1)

    def classify_sequence(self, features):
        """Read (B, time, 128) and return one raw logit per window."""
        _, final_state = self.gru(features)
        return self.classifier(final_state[-1]).squeeze(-1)


class AirplaneCNNGRU(TemporalWindowClassifier):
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
        if time_bins != 30:
            raise ValueError("AirplaneCNNGRU requires time_bins=30.")
        # Preserve the original initialization order and checkpoint keys.
        super().__init__(
            gru_num_layers=gru_num_layers,
            encoder=LFEncoder(time_kernel_sizes=encoder_time_kernels),
        )

    def forward(self, lf: torch.Tensor) -> torch.Tensor:
        features = self.encoder(lf)  # (B, 30 time, 128 features)
        return self.classify_sequence(features)
