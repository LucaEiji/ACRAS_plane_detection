"""Train window classifiers on day-based acoustic observations.

Use day-based splits and statistics fitted only on training data.
"""

import json
import os
import random
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import polars as pl
import torch
from hydra.utils import get_class, instantiate
from omegaconf import OmegaConf
from sklearn.metrics import average_precision_score, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

from acras.checkpoints import load_checkpoint
from acras.data.sonic_feature_dataset import SonicFeatureDataset


def check_inputs(
    splits, output_dir, time_bins, dataset_cls=SonicFeatureDataset,
    dataset_init_kwargs=None,
):
    """Check files, day-based splits, and training labels."""
    if not all(splits):
        raise ValueError("All splits must contain files")

    files = [file for split in splits for file in split]
    if len(set(files)) != len(files):
        raise ValueError("Splits contain overlapping or duplicate files")

    seen_days = set()
    for split in splits:
        days = {file.stem for file in split}
        if seen_days & days:
            raise ValueError("Keep files from the same day in the same split")
        seen_days.update(days)

    if any(
        (output_dir / name).exists()
        for name in ("best.pt", "history.csv", "metrics.json")
    ):
        raise FileExistsError("Choose a new output directory for each run")

    for file in files:
        if not file.is_file():
            raise FileNotFoundError(file)

    dataset_init_kwargs = dataset_init_kwargs or {}
    for split in splits:
        if len(dataset_cls(split, time_bins=time_bins, **dataset_init_kwargs)) == 0:
            raise ValueError("Every split must contain at least one window")

    labels = pl.concat(
        [pl.read_parquet(file, columns=["label"]) for file in splits[0]]
    )["label"].to_list()
    if set(labels) != {0, 1}:
        raise ValueError("Training data must contain both binary classes, 0 and 1")
    return labels.count(0), labels.count(1)


def classification_metrics(targets, probabilities, threshold=0.5):
    """Compute binary metrics from probabilities; AP needs both classes."""
    predictions = np.asarray(probabilities) >= threshold
    tn, fp, fn, tp = confusion_matrix(targets, predictions, labels=[0, 1]).ravel()

    return {
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / max(tp + fn, 1)),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "average_precision": (
            float(average_precision_score(targets, probabilities))
            if len(set(targets)) == 2
            else None
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def run_epoch(
    model, loader, criterion, device, optimizer=None, threshold=0.5,
    return_predictions=False,
):
    """Train when an optimizer is supplied; otherwise evaluate without gradients."""
    model.train(optimizer is not None)
    total_loss, targets, probabilities = 0.0, [], []
    with torch.set_grad_enabled(optimizer is not None):
        for inputs, labels in loader:
            inputs, labels = move_inputs_to_device(inputs, device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError("Loss is not finite")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.numel()
            targets.extend(labels.detach().reshape(-1).cpu().tolist())
            probabilities.extend(logits.detach().sigmoid().reshape(-1).cpu().tolist())
    if not targets:
        raise ValueError("Cannot run an epoch on an empty split")

    metrics = {
        "loss": total_loss / len(targets),
        "count": len(targets),
        **classification_metrics(targets, probabilities, threshold),
    }
    if return_predictions:
        return metrics, targets, probabilities
    return metrics


def move_inputs_to_device(inputs, device):
    """Move either a legacy tensor or a mapping of feature tensors."""
    if isinstance(inputs, torch.Tensor):
        return inputs.to(device)
    if isinstance(inputs, Mapping):
        return {
            name: move_inputs_to_device(value, device)
            for name, value in inputs.items()
        }
    raise TypeError(f"Unsupported model input type: {type(inputs).__name__}")


def normalization_kwargs(fitted):
    """Adapt a dataset's fitted statistics to its constructor arguments."""
    if isinstance(fitted, tuple) and len(fitted) == 2:
        mean, std = fitted
        return {"mean": mean, "std": std}
    if isinstance(fitted, Mapping):
        return {"normalization": dict(fitted)}
    raise TypeError("fit_normalization must return (mean, std) or a mapping")


def train_model(
    train_files,
    val_files,
    test_files,
    output_dir,
    *,
    time_bins=30,
    batch_size=32,
    epochs=20,
    learning_rate=0.001,
    weight_decay=0.0001,
    balance_classes=True,
    threshold=0.5,
    seed=42,
    deterministic=False,
    device="auto",
    model_config=None,
    model_class="acras.model.jet_detector.AirplaneCNN",
    dataset_class="acras.data.sonic_feature_dataset.SonicFeatureDataset",
    dataset_features=None,
    train_transform=None,
    evaluate_test=True,
):
    """Train, restore the best validation checkpoint, and optionally test once."""
    if batch_size <= 0 or epochs <= 0 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError(
            "Use positive batch_size, epochs, learning_rate; weight_decay >= 0"
        )
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    supplied_splits = [
        [Path(file).resolve() for file in files]
        for files in (train_files, val_files, test_files)
    ]
    train_files, val_files, test_files = supplied_splits
    splits = supplied_splits if evaluate_test else supplied_splits[:2]
    output_dir = Path(output_dir)

    dataset_cls = get_class(dataset_class)
    dataset_init_kwargs = (
        {"features": list(dataset_features)} if dataset_features is not None else {}
    )
    negatives, positives = check_inputs(
        splits, output_dir, time_bins, dataset_cls, dataset_init_kwargs
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    if device == "auto":
        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    augmentation = instantiate(train_transform) if train_transform is not None else None

    # Use training statistics to normalize every split.
    train_data = dataset_cls(
        train_files, time_bins=time_bins, **dataset_init_kwargs
    )
    dataset_kwargs = {
        **dataset_init_kwargs,
        **normalization_kwargs(train_data.fit_normalization()),
    }
    del train_data

    def make_loader(files, shuffle=False, training=False):
        transform_kwargs = {"transform": augmentation} if training else {}
        data = dataset_cls(
            files, time_bins=time_bins, **dataset_kwargs, **transform_kwargs
        )
        return DataLoader(
            data,
            batch_size=batch_size,
            shuffle=shuffle and len(data) > 0,
            num_workers=0,
            generator=generator,
        )

    # Keep model_class for direct callers and older checkpoint metadata.
    resolved_model = (
        OmegaConf.to_container(OmegaConf.create(model_config), resolve=True)
        if model_config is not None
        else {"_target_": model_class}
    )
    resolved_model = {**resolved_model, "time_bins": time_bins}
    model = instantiate(resolved_model).to(device)
    pos_weight = negatives / positives if balance_classes else 1.0
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )

    print(
        f"Device: {device} | Training labels: "
        f"{negatives} negative, {positives} positive",
        flush=True,
    )

    history, best_loss = [], float("inf")
    checkpoint_file = output_dir / "best.pt"

    for epoch in range(1, epochs + 1):
        # Shuffle days, then shuffle windows within each day.
        loss_sum, count = 0.0, 0
        for file in rng.sample(train_files, len(train_files)):
            loader = make_loader([file], shuffle=True, training=True)
            if len(loader):
                training = run_epoch(
                    model, loader, criterion, device, optimizer, threshold
                )
                loss_sum += training["loss"] * training["count"]
                count += training["count"]
            del loader

        validation = run_epoch(
            model, make_loader(val_files), criterion, device, threshold=threshold
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / count,
                **{f"val_{key}": value for key, value in validation.items()},
            }
        )
        pl.DataFrame(history).write_csv(output_dir / "history.csv")

        print(
            f"Epoch {epoch}/{epochs} | train {loss_sum / count:.4f} | "
            f"val {validation['loss']:.4f} | F1 {validation['f1']:.3f}",
            flush=True,
        )

        if validation["loss"] < best_loss:
            best_loss = validation["loss"]
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_config": resolved_model,
                "model_class": resolved_model["_target_"],
                "dataset_class": dataset_class,
                "dataset_kwargs": dataset_kwargs,
                "time_bins": time_bins,
                "threshold": threshold,
                "pos_weight": pos_weight,
                "epoch": epoch,
                "val_loss": best_loss,
            }
            if "mean" in dataset_kwargs:
                checkpoint.update(dataset_kwargs)
            torch.save(checkpoint, checkpoint_file)

    model, _ = load_checkpoint(checkpoint_file, device)
    validation_metrics, targets, probabilities = run_epoch(
        model, make_loader(val_files), criterion, device,
        threshold=threshold, return_predictions=True,
    )
    (output_dir / "validation_metrics.json").write_text(
        json.dumps(validation_metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    metadata = pl.concat(
        [
            pl.read_parquet(file, columns=["station_id", "window_start", "label"])
            .with_row_index("row")
            .with_columns(pl.lit(file.stem).alias("day"))
            for file in val_files
        ]
    )
    if metadata.height != len(targets) or metadata["label"].to_list() != targets:
        raise ValueError("Validation predictions do not match Parquet row order")
    metadata.with_columns(pl.Series("score", probabilities)).write_parquet(
        output_dir / "validation_predictions.parquet"
    )
    if not evaluate_test:
        return validation_metrics

    metrics = run_epoch(
        model, make_loader(test_files), criterion, device, threshold=threshold
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return metrics
