"""Evaluate a selected checkpoint on held-out days using Hydra configuration."""

import json

import hydra
import numpy as np
import polars as pl
import torch
from hydra.utils import get_class
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from acras.checkpoints import load_checkpoint
from acras.paths import PROJECT_ROOT
from acras.training import classification_metrics, run_epoch

LEGACY_LF_DATASET = "acras.data.lf_spectrogram_dataset.LfSpectrogramDataset"


def dataset_class_from_checkpoint(path):
    """Read old LF checkpoints without retaining their former dataset class."""
    if path == LEGACY_LF_DATASET:
        path = "acras.data.sonic_feature_dataset.SonicFeatureDataset"
    return get_class(path)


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


@hydra.main(version_base=None, config_path="../configs", config_name="evaluate")
def main(cfg: DictConfig) -> None:
    checkpoint_file = PROJECT_ROOT / cfg.checkpoint
    training_config = OmegaConf.load(checkpoint_file.parent / "config.yaml")
    previously_used = set(training_config.train_dates) | set(training_config.val_dates)
    if not cfg.test_dates or previously_used.intersection(cfg.test_dates):
        raise ValueError(
            "Provide held-out test dates absent from training and validation"
        )
    if cfg.batch_size <= 0:
        raise ValueError("batch_size must be positive")

    device = cfg.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    model, checkpoint = load_checkpoint(checkpoint_file, device)
    threshold = checkpoint["threshold"] if cfg.threshold is None else cfg.threshold
    if cfg.threshold_source not in ("checkpoint", "validation_f1"):
        raise ValueError("threshold_source must be checkpoint or validation_f1")
    if cfg.threshold_source == "validation_f1":
        if cfg.threshold is not None:
            raise ValueError("Specify threshold or validation selection, not both")
        threshold = validation_f1_threshold(
            checkpoint_file.parent / "validation_predictions.parquet"
        )
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    dataset_dir = PROJECT_ROOT / training_config.dataset_dir
    files = [dataset_dir / f"{day}.parquet" for day in cfg.test_dates]
    for file in files:
        if not file.is_file():
            raise FileNotFoundError(file)
    dataset_cls = dataset_class_from_checkpoint(checkpoint["dataset_class"])
    dataset_kwargs = checkpoint.get("dataset_kwargs") or {
        "mean": checkpoint["mean"],
        "std": checkpoint["std"],
    }
    dataset = dataset_cls(
        files,
        time_bins=checkpoint["time_bins"],
        **dataset_kwargs,
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(checkpoint["pos_weight"], device=device)
    )
    metrics, targets, scores = run_epoch(
        model,
        DataLoader(dataset, batch_size=cfg.batch_size, num_workers=0),
        criterion,
        device,
        threshold=threshold,
        return_predictions=True,
    )
    metrics["auroc"] = (
        float(roc_auc_score(targets, scores)) if len(set(targets)) == 2 else None
    )
    metrics["at_threshold_0_5"] = classification_metrics(targets, scores, 0.5)
    metadata = pl.concat(
        [
            pl.read_parquet(file, columns=["station_id", "window_start", "label"])
            .with_row_index("row")
            .with_columns(pl.lit(file.stem).alias("day"))
            for file in files
        ]
    )
    if metadata.height != len(targets) or metadata["label"].to_list() != targets:
        raise ValueError("Test predictions do not match Parquet row order")
    output_dir = PROJECT_ROOT / cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    cfg.threshold = float(threshold)
    OmegaConf.save(cfg, output_dir / "config.yaml", resolve=True)
    metadata.with_columns(pl.Series("score", scores)).write_parquet(
        output_dir / "test_predictions.parquet"
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Test F1: {metrics['f1']:.3f} | Results: {output_dir}")


if __name__ == "__main__":
    main()
