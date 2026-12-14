"""Fuse aligned LF and angular summaries before temporal classification."""

from acras.model.angular_summaries import AngularSummaryEncoder
from acras.model.multimodal_cnn_gru import MultimodalCNNGRU


class SummaryCNNGRU(MultimodalCNNGRU):
    """Accept lf, azimuth and elevation mappings and produce (B,) logits."""

    def __init__(
        self,
        time_bins=30,
        encoder_time_kernels=(3, 3, 3),
        gru_num_layers=1,
        angular_embedding_size=16,
        include_peak_features=False,
        peak_exclusion_bins=3,
    ):
        super().__init__(time_bins, encoder_time_kernels, gru_num_layers)
        self.azimuth_encoder = AngularSummaryEncoder(
            180,
            circular=True,
            embedding_size=angular_embedding_size,
            include_peak_features=include_peak_features,
            peak_exclusion_bins=peak_exclusion_bins,
        )
        self.elevation_encoder = AngularSummaryEncoder(
            45,
            circular=False,
            embedding_size=angular_embedding_size,
            include_peak_features=include_peak_features,
            peak_exclusion_bins=peak_exclusion_bins,
        )
        self.initialize_fusion(angular_embedding_size)
