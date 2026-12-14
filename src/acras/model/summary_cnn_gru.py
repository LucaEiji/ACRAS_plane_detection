"""Fuse aligned LF and angular summaries before temporal classification."""

import torch
from torch import nn

from acras.model.angular_summaries import AngularSummaryEncoder
from acras.model.cnn_encoder import LFEncoder
from acras.model.cnn_gru import TemporalWindowClassifier


class SummaryCNNGRU(TemporalWindowClassifier):
    """Accept lf, azimuth and elevation mappings and produce (B,) logits."""

    def __init__(
        self,
        time_bins=30,
        encoder_time_kernels=(3, 3, 3),
        gru_num_layers=1,
        angular_embedding_size=16,
    ):
        super().__init__(gru_num_layers=gru_num_layers)
        if time_bins != 30:
            raise ValueError("SummaryCNNGRU requires time_bins=30")
        self.encoder = LFEncoder(time_kernel_sizes=encoder_time_kernels)
        self.azimuth_encoder = AngularSummaryEncoder(
            180, circular=True, embedding_size=angular_embedding_size
        )
        self.elevation_encoder = AngularSummaryEncoder(
            45, circular=False, embedding_size=angular_embedding_size
        )
        self.fusion = nn.Sequential(
            nn.Linear(128 + 2 * angular_embedding_size, 128), nn.ReLU()
        )

    def forward(self, inputs):
        lf = self.encoder(inputs["lf"])  # (B, 30 time steps, 128)
        azimuth = self.azimuth_encoder(inputs["azimuth"])
        elevation = self.elevation_encoder(inputs["elevation"])
        if azimuth.shape[:2] != lf.shape[:2] or elevation.shape[:2] != lf.shape[:2]:
            raise ValueError("All modalities must share batch and time axes")
        fused = self.fusion(torch.cat((lf, azimuth, elevation), dim=-1))
        return self.classify_sequence(fused)
