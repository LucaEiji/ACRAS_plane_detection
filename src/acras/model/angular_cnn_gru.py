"""CNN–GRU with separate learned DOA and elevation encoders."""

from acras.model.angular_cnn_encoder import AngularCNNEncoder
from acras.model.multimodal_cnn_gru import MultimodalCNNGRU


class AngularCNNGRU(MultimodalCNNGRU):
    """Fuse LF and angular CNN features at every second before the shared GRU."""

    def __init__(
        self,
        time_bins=30,
        encoder_time_kernels=(3, 3, 3),
        gru_num_layers=1,
        angular_embedding_size=16,
        azimuth_channels=(16, 32),
        elevation_channels=(8, 16),
        angular_time_kernel=3,
        azimuth_kernel=5,
        elevation_kernel=3,
        angular_pooling="average",
    ):
        super().__init__(time_bins, encoder_time_kernels, gru_num_layers)
        self.azimuth_encoder = AngularCNNEncoder(
            bins=180,
            circular=True,
            channels=azimuth_channels,
            time_kernel=angular_time_kernel,
            angle_kernel=azimuth_kernel,
            embedding_size=angular_embedding_size,
            pooling=angular_pooling,
        )
        self.elevation_encoder = AngularCNNEncoder(
            bins=45,
            circular=False,
            channels=elevation_channels,
            time_kernel=angular_time_kernel,
            angle_kernel=elevation_kernel,
            embedding_size=angular_embedding_size,
            pooling=angular_pooling,
        )
        self.initialize_fusion(angular_embedding_size)
