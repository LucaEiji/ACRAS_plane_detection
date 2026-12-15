"""Shared per-second fusion of LF and angular encodings before a GRU."""

import torch
from torch import nn

from acras.model.cnn_encoder import LFEncoder
from acras.model.cnn_gru import TemporalWindowClassifier


class MultimodalCNNGRU(TemporalWindowClassifier):
    """Subclasses supply azimuth/elevation encoders with equal output widths."""

    def __init__(self, time_bins=30, encoder_time_kernels=(3, 3, 3), gru_num_layers=1):
        super().__init__(gru_num_layers=gru_num_layers)
        if time_bins != 30:
            raise ValueError("MultimodalCNNGRU requires time_bins=30")
        self.encoder = LFEncoder(time_kernel_sizes=encoder_time_kernels)

    def initialize_fusion(self, angular_embedding_size):
        self.fusion = nn.Sequential(
            nn.Linear(128 + 2 * angular_embedding_size, 128), nn.ReLU()
        )

    def encode_sequence(self, inputs):
        """Return aligned LF/angular features shaped (B, 30 time, 128)."""
        lf = self.encoder(inputs["lf"])
        azimuth = self.azimuth_encoder(inputs["azimuth"])
        elevation = self.elevation_encoder(inputs["elevation"])
        if azimuth.shape[:2] != lf.shape[:2] or elevation.shape[:2] != lf.shape[:2]:
            raise ValueError("All modalities must share batch and time axes")
        return self.fusion(torch.cat((lf, azimuth, elevation), dim=-1))

    def forward(self, inputs):
        return self.classify_sequence(self.encode_sequence(inputs))
