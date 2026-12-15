"""Jointly trained VLF fusion before or after temporal encoding."""

import torch
from torch import nn

from acras.model.angular_cnn_gru import AngularCNNGRU
from acras.model.cnn_encoder import VLFEncoder


class VLFAngularCNNGRU(AngularCNNGRU):
    """Share LF/angular and VLF feature extraction between fusion methods.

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

    def encode_modalities(self, inputs):
        lf = self.encode_sequence(inputs)  # (B, 30 time steps, 128)
        vlf = self.vlf_encoder(inputs["vlf"])
        if lf.shape[:2] != vlf.shape[:2]:
            raise ValueError("LF/angular and VLF inputs must share batch and time axes")
        return lf, vlf


class VLFCNNGRU(VLFAngularCNNGRU):
    """Fuse aligned per-second features before the existing shared GRU."""

    def __init__(self, **encoder_options):
        super().__init__(**encoder_options)
        self.vlf_fusion = nn.Sequential(
            nn.Linear(128 + self.vlf_encoder.embedding_size, 128), nn.ReLU()
        )

    def forward(self, inputs):
        lf, vlf = self.encode_modalities(inputs)
        fused = self.vlf_fusion(torch.cat((lf, vlf), dim=-1))
        return self.classify_sequence(fused)


class VLFSeparateGRU(VLFAngularCNNGRU):
    """Fuse final LF/angular and VLF GRU states using one learned classifier.

    Both branches train jointly from the final classification loss. With the
    defaults, the 128-feature LF state joins a 64-feature VLF state; the head
    maps 192 -> 32 -> 1. There are no branch-specific detection scores/losses.
    """

    def __init__(
        self,
        vlf_hidden_size=64,
        vlf_gru_num_layers=1,
        classifier_hidden_size=32,
        **encoder_options,
    ):
        for name, value in (
            ("vlf_hidden_size", vlf_hidden_size),
            ("vlf_gru_num_layers", vlf_gru_num_layers),
            ("classifier_hidden_size", classifier_hidden_size),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        super().__init__(**encoder_options)
        self.vlf_gru = nn.GRU(
            input_size=self.vlf_encoder.embedding_size,
            hidden_size=vlf_hidden_size,
            num_layers=vlf_gru_num_layers,
            batch_first=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(self.gru.hidden_size + vlf_hidden_size, classifier_hidden_size),
            nn.ReLU(),
            nn.Linear(classifier_hidden_size, 1),
        )

    def forward(self, inputs):
        lf, vlf = self.encode_modalities(inputs)
        _, lf_state = self.gru(lf)
        _, vlf_state = self.vlf_gru(vlf)
        combined = torch.cat((lf_state[-1], vlf_state[-1]), dim=-1)
        return self.classifier(combined).squeeze(-1)
