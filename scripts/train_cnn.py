"""Train on prepared Polars Parquet windows; see configs/cnn.yaml for settings."""

import json
import random
from math import isfinite

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader

from acras.data.cnn_windows import WindowDataset, load_splits, normalization_stats
from acras.models.cnn import build_model
from acras.models.cnn_metrics import classification_metrics
from acras.paths import PROJECT_ROOT


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    model.train(optimizer is not None)
    total_loss, labels_all, scores_all = 0.0, [], []
    with torch.set_grad_enabled(optimizer is not None):
        for spectra, labels in loader:
            spectra, labels = spectra.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad()
            logits = model(spectra)
            loss = loss_fn(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            labels_all.extend(labels.detach().cpu().tolist())
            scores_all.extend(logits.detach().cpu().tolist())
    metrics = classification_metrics(labels_all, scores_all)
    metrics["loss"] = total_loss / len(labels_all)
    return metrics


class EarlyStopping:
    """Track consecutive epochs without a sufficient validation loss decrease."""

    def __init__(self, patience, min_delta):
        if patience < 0 or not isfinite(min_delta) or min_delta < 0:
            raise ValueError("Invalid early stopping settings")
        self.patience = patience
        self.min_delta = min_delta
        self.reference_loss = float("inf")
        self.wait = 0

    def update(self, loss):
        if not isfinite(loss):
            raise ValueError("Validation loss must be finite")
        if loss < self.reference_loss - self.min_delta:
            self.reference_loss = loss
            self.wait = 0
        else:
            self.wait += 1
        return self.patience > 0 and self.wait >= self.patience


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested {requested}, but CUDA is unavailable "
            f"(PyTorch {torch.__version__}, built for CUDA {torch.version.cuda}). "
            "Check the GPU allocation and node driver with nvidia-smi."
        )
    return device


def train(cfg: DictConfig) -> None:
    if (
        cfg.epochs < 1
        or cfg.batch_size < 1
        or cfg.learning_rate <= 0
        or cfg.weight_decay < 0
    ):
        raise ValueError("Invalid training hyperparameters")
    stopping = EarlyStopping(
        cfg.get("early_stopping_patience", 0), cfg.get("early_stopping_min_delta", 0.0)
    )
    smoke_test = cfg.get("smoke_test", False)
    if smoke_test and (cfg.mode != "multi_day" or cfg.epochs != 1):
        raise ValueError("Smoke testing requires mode=multi_day and epochs=1")
    if smoke_test and (PROJECT_ROOT / cfg.output_dir).exists():
        # The batch launcher reserves an empty directory before entering Python.
        if any((PROJECT_ROOT / cfg.output_dir).iterdir()):
            raise ValueError("Smoke testing requires an empty output directory")
    device = resolve_device(cfg.device)
    print(f"PyTorch {torch.__version__}; device={device}", flush=True)
    if device.type == "cuda":
        print(
            f"CUDA {torch.version.cuda}; GPU: {torch.cuda.get_device_name(device)}",
            flush=True,
        )
    if smoke_test:
        print("SMOKE: using up to 8 windows per Parquet for one epoch.", flush=True)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    train_rows, validation_rows, test_rows = load_splits(
        cfg, limit_per_file=8 if smoke_test else None
    )
    if cfg.mode == "single_day":
        print("EXPLORATORY: single-day validation is not an independent evaluation.")
    mean, std = normalization_stats(train_rows)
    shape = train_rows[0][0].shape

    def loader(rows, shuffle=False):
        # Keep training order independent of model initialization and dropout RNG.
        generator = torch.Generator().manual_seed(cfg.seed) if shuffle else None
        return DataLoader(
            WindowDataset(rows, mean, std, shape),
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            generator=generator,
        )

    train_loader, val_loader = loader(train_rows, True), loader(validation_rows)
    test_loader = loader(test_rows) if test_rows else None
    output_dir = PROJECT_ROOT / cfg.output_dir
    result = fit(
        cfg,
        (train_loader, val_loader, test_loader),
        device,
        stopping,
        {"mean": mean, "std": std},
        output_dir,
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )


def fit(cfg, loaders, device: torch.device, stopping, normalization, output_dir):
    """Train until the cap or plateau and save the first strict loss minimum."""
    train_loader, val_loader, test_loader = loaders
    version = cfg.cnn_variant
    model = build_model(version, tuple(cfg.channels), cfg.dropout)
    # PyTorch accepts device and memory_format together at runtime.
    model.to(device=device, memory_format=torch.channels_last)  # pyright: ignore[reportCallIssue]
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    loss_fn = nn.BCEWithLogitsLoss()
    output_dir.mkdir(parents=True, exist_ok=True)
    history, best_loss, best_state, best_epoch = [], float("inf"), None, None
    for epoch in range(1, cfg.epochs + 1):
        train_metrics = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_metrics = run_epoch(model, val_loader, loss_fn, device)
        should_stop = stopping.update(val_metrics["loss"])
        history.append(
            {"epoch": epoch, "train": train_metrics, "validation": val_metrics}
        )
        print(
            f"Epoch {epoch}: validation loss={val_metrics['loss']:.4f}, "
            f"F1={val_metrics['f1']:.4f}",
            flush=True,
        )
        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            saved_config = OmegaConf.to_container(cfg, resolve=True)
            assert isinstance(saved_config, dict)
            # Keep the checkpoint key used by the archived runs and evaluators.
            saved_config["model"] = saved_config.pop("cnn_variant")
            torch.save(
                {
                    "model_state_dict": best_state,
                    "epoch": epoch,
                    "validation_loss": best_loss,
                    "normalization": normalization,
                    "config": saved_config,
                },
                output_dir / "best.pt",
            )
        if should_stop and epoch < cfg.epochs:
            print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
            break
    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint")
    result = {
        "mode": cfg.mode,
        "model": version,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "stopped_early": len(history) < cfg.epochs,
        "history": history,
    }
    if test_loader is not None:
        model.load_state_dict(best_state)
        result["test"] = run_epoch(model, test_loader, loss_fn, device)
    return result


@hydra.main(version_base=None, config_path="../configs", config_name="cnn")
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()
