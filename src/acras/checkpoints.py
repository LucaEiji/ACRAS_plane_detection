"""Restore trained models using the architecture saved with their weights."""

from pathlib import Path

import numpy as np
import polars as pl
import torch
from hydra.utils import instantiate


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    """Return an evaluation-ready model and its checkpoint metadata."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model_config = checkpoint.get("model_config") or {
        "_target_": checkpoint["model_class"],
        "time_bins": checkpoint["time_bins"],
    }
    model = instantiate(model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def validation_f1_threshold(file):
    """Select a threshold exclusively from saved validation predictions."""
    data = pl.read_parquet(file, columns=["label", "score"])
    scores, labels = data["score"].to_numpy(), data["label"].to_numpy()
    if set(labels) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError("Threshold selection needs finite scores and both classes")
    order = np.argsort(-scores, kind="stable")
    scores, labels = scores[order], labels[order]
    ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    tp = np.cumsum(labels)[ends]
    f1 = 2 * tp / (ends + 1 + labels.sum())
    return float(scores[ends[np.argmax(f1)]])


def resolve_threshold(checkpoint_file, checkpoint, threshold=None, source="checkpoint"):
    """Resolve a fixed threshold, optionally selected from validation scores only."""
    if source not in ("checkpoint", "validation_f1"):
        raise ValueError("threshold_source must be checkpoint or validation_f1")
    if source == "validation_f1":
        if threshold is not None:
            raise ValueError("Specify threshold or validation selection, not both")
        threshold = validation_f1_threshold(
            Path(checkpoint_file).parent / "validation_predictions.parquet"
        )
    elif threshold is None:
        threshold = checkpoint["threshold"]
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    return float(threshold)
