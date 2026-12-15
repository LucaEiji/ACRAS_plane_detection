"""Fuse VLF features with the existing LF/angular sequence before its GRU."""

import torch
from torch import nn

from acras.model.angular_cnn_gru import AngularCNNGRU
from acras.model.cnn_encoder import VLFEncoder


class VLFCNNGRU(AngularCNNGRU):
    """Reuse angular CNN options and the existing 128-input GRU/classifier.

    Inputs are the dataset mapping lf, azimuth, elevation and vlf. Only LF
    azimuth receives directional augmentation; VLF contains spectra only.
    """

    def __init__(
        self,
        vlf_channels=(16, 32, 32),
        vlf_time_kernels=(3, 3, 3),
        vlf_frequency_kernels=(7, 5, 3),
        vlf_embedding_size=32,
        **angular_options,
    ):
        super().__init__(**angular_options)
        self.vlf_encoder = VLFEncoder(
            channels=vlf_channels,
            time_kernels=vlf_time_kernels,
            frequency_kernels=vlf_frequency_kernels,
            embedding_size=vlf_embedding_size,
        )
        self.vlf_fusion = nn.Sequential(
            nn.Linear(128 + vlf_embedding_size, 128), nn.ReLU()
        )

    def forward(self, inputs):
        lf = self.encode_sequence(inputs)  # (B, 30 time steps, 128)
        vlf = self.vlf_encoder(inputs["vlf"])  # (B, 30 time steps, 32)
        if lf.shape[:2] != vlf.shape[:2]:
            raise ValueError("LF/angular and VLF inputs must share batch and time axes")
        fused = self.vlf_fusion(torch.cat((lf, vlf), dim=-1))
        return self.classify_sequence(fused)
