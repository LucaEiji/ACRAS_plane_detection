"""Small CNN for LF spectrogram windows.

Input: LF (batch, 801, 30), frequency before time.
A singleton channel dimension, e.g. (batch, 1, 801, 30), is also accepted.
Bins must be ordered from low to high frequency and oldest to newest time.
Pass floating-point inputs, normalized using statistics fitted on training data.
Returns one logit per window. Use BCEWithLogitsLoss for training and sigmoid
for probabilities. Labels determine whether the output means presence now or
presence anywhere in the window. No training or preprocessing is performed here.
"""

from torch import nn


def make_features():
    """Input/output layout: (batch, channels, time, frequency)."""
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d((1, 2)),  # Reduce frequency only; keep all time positions.
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d((1, 2)),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
    )


def make_classifier(time_bins):
    """Convert (B, 64, T) features into one logit per window."""
    return nn.Sequential(
        nn.Flatten(start_dim=1),  # (B, 64 * T)
        nn.Linear(64 * time_bins, 32),  # (B, 32)
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(32, 1),  # (B, 1)
    )


class AirplaneCNN(nn.Module):
    """Extract LF features and classify with time-specific weights.

    Call model(lf). time_bins must match the fixed input window length.
    For time_bins=30 the model has 84,801 trainable parameters.
    """

    def __init__(self, time_bins=30):
        super().__init__()
        self.time_bins = time_bins
        self.features = make_features()
        self.classifier = make_classifier(time_bins)

    def forward(self, lf):
        # Accept batches with or without an explicit singleton channel.
        if lf.ndim == 3:
            lf = lf.unsqueeze(1)
        if lf.ndim != 4 or lf.shape[1:] != (1, 801, self.time_bins):
            raise ValueError(
                f"LF must have shape (B, 801, {self.time_bins}) "
                f"or (B, 1, 801, {self.time_bins})."
            )

        x = lf.transpose(2, 3)  # (B, 1, T, 801): layout for make_features.
        x = self.features(x)  # (B, 64, T, 200)
        x = x.mean(dim=-1)  # (B, 64, T): average frequency only.
        return self.classifier(x).squeeze(-1)  # (B,): one logit per window.
