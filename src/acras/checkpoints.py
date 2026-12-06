"""Restore trained models using the architecture saved with their weights."""

from pathlib import Path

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
