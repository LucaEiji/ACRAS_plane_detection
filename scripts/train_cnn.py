"""Train on prepared Polars Parquet windows; see configs/cnn.yaml for settings."""

import json
import random
from datetime import timedelta
from math import isfinite
from zoneinfo import ZoneInfo

import hydra
import numpy as np
import polars as pl
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader, Dataset

from acras.models.cnn import build_model
from acras.paths import PROJECT_ROOT


def load_windows(paths, feature, timezone, *, limit_per_file=None):
    """Load nested Polars lists and retain timestamps for leakage-safe splits."""
    rows = []
    zone = ZoneInfo(timezone)
    for path in paths:
        frame = pl.read_parquet(
            path,
            columns=[feature, "label", "window_start", "window_end"],
            n_rows=limit_per_file,
        )
        for spectrum, label, start, end in frame.iter_rows():
            if (
                start is None
                or end is None
                or start.utcoffset() is None
                or end.utcoffset() is None
            ):
                raise ValueError(
                    f"Timezone-aware window timestamps are required: {path}"
                )
            if end <= start:
                raise ValueError(f"Invalid window interval in {path}")
            day = start.astimezone(zone).date()
            if (end - timedelta(microseconds=1)).astimezone(zone).date() != day:
                raise ValueError(f"Window crosses a local calendar day in {path}")
            try:
                array = np.asarray(spectrum, dtype=np.float32)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid spectrogram in {path}") from exc
            if array.ndim != 2 or not array.size or not np.isfinite(array).all():
                raise ValueError(
                    f"Expected a finite, nonempty 2D spectrogram in {path}"
                )
            if label not in (0, 1):
                raise ValueError(f"Expected binary label in {path}, got {label!r}")
            rows.append((array, int(label), start, end, day))
    if not rows:
        raise ValueError("A dataset split contains no windows")
    return rows


def validate_days(*splits):
    """Reject calendar-day overlap even if different files contain the same day."""
    seen = set()
    for rows in splits:
        days = {row[4] for row in rows}
        if seen & days:
            raise ValueError("Calendar days must not overlap between splits")
        seen.update(days)


def chronological_split(rows, validation_fraction):
    """Split one day by time and discard training windows crossing the boundary."""
    if not 0 < validation_fraction < 1 or len({row[4] for row in rows}) != 1:
        raise ValueError(
            "Single-day mode needs one calendar day and a fraction in (0, 1)"
        )
    rows = sorted(rows, key=lambda row: row[2])
    index = int(len(rows) * (1 - validation_fraction))
    if index <= 0 or index >= len(rows):
        raise ValueError("Not enough windows for chronological splitting")
    boundary = rows[index][2]
    train = [row for row in rows if row[3] <= boundary]
    validation = [row for row in rows if row[2] >= boundary]
    if not train or not validation:
        raise ValueError("Chronological split has an empty partition")
    return train, validation


def normalization_stats(rows):
    """Compute scalar population statistics from training spectra only."""
    count = sum(row[0].size for row in rows)
    mean = sum(np.sum(row[0], dtype=np.float64) for row in rows) / count
    variance = (
        sum(np.square(row[0].astype(np.float64) - mean).sum() for row in rows) / count
    )
    std = float(np.sqrt(variance))
    return float(mean), std if std > 0 else 1.0


class WindowDataset(Dataset):
    def __init__(self, rows, mean, std, shape):
        if any(row[0].shape != shape for row in rows):
            raise ValueError("All spectrogram shapes must match")
        self.rows, self.mean, self.std = rows, mean, std

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        spectrum, label, *_ = self.rows[index]
        normalized = (spectrum - self.mean) / self.std
        return torch.from_numpy(normalized).unsqueeze(0), torch.tensor(
            label, dtype=torch.float32
        )


def classification_metrics(labels, scores):
    """PR-AUC is average precision; undefined when there are no positive labels."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores)
    predicted = scores >= 0  # sigmoid(logit) >= 0.5
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn = int(np.sum(~predicted & (labels == 1)))
    tn = int(np.sum(~predicted & (labels == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ap = None
    if tp + fn:
        order = np.argsort(-scores, kind="stable")
        sorted_labels, sorted_scores = labels[order], scores[order]
        # Evaluate tied scores as a group.
        group_ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(labels) - 1]
        cumulative_positives = np.cumsum(sorted_labels)[group_ends]
        ap = float(
            np.sum(
                np.diff(np.r_[0, cumulative_positives])
                * cumulative_positives
                / (group_ends + 1)
            )
            / (tp + fn)
        )
    return {
        "accuracy": (tp + tn) / len(labels),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc_average_precision": ap,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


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


def resolve_device(requested):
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


@hydra.main(version_base=None, config_path="../configs", config_name="cnn")
def main(cfg: DictConfig) -> None:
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

    def load(paths):
        resolved = [(PROJECT_ROOT / str(path)).resolve() for path in paths]
        if len(resolved) != len(set(resolved)):
            raise ValueError("Duplicate paths within a split")
        if smoke_test:
            return load_windows(resolved, cfg.feature, cfg.timezone, limit_per_file=8)
        return load_windows(resolved, cfg.feature, cfg.timezone)

    if cfg.mode == "multi_day":
        train_rows, validation_rows = load(cfg.train_files), load(cfg.validation_files)
        test_rows = load(cfg.test_files) if cfg.test_files else None
        if test_rows is not None:
            validate_days(train_rows, validation_rows, test_rows)
        else:
            validate_days(train_rows, validation_rows)
    elif cfg.mode == "single_day":
        if cfg.validation_files or cfg.test_files:
            raise ValueError("Single-day mode uses train_files only")
        train_rows, validation_rows = chronological_split(
            load(cfg.train_files), cfg.validation_fraction
        )
        test_rows = None
        print("EXPLORATORY: single-day validation is not an independent evaluation.")
    else:
        raise ValueError("mode must be multi_day or single_day")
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
    version = cfg.get("model", "v1")
    model = build_model(version, tuple(cfg.channels), cfg.dropout).to(
        device=device, memory_format=torch.channels_last
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    loss_fn = nn.BCEWithLogitsLoss()
    output_dir = PROJECT_ROOT / cfg.output_dir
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
            torch.save(
                {
                    "model_state_dict": best_state,
                    "epoch": epoch,
                    "validation_loss": best_loss,
                    "normalization": {"mean": mean, "std": std},
                    "config": OmegaConf.to_container(cfg, resolve=True),
                },
                output_dir / "best.pt",
            )
        if should_stop and epoch < cfg.epochs:
            print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
            break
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
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
