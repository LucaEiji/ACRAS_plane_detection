"""Plot CNN training history and optionally evaluate its validation partition."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.utils.data import DataLoader
from train_cnn import (
    WindowDataset,
    chronological_split,
    load_windows,
    resolve_device,
    validate_days,
)

from acras.models.cnn import build_model
from acras.paths import PROJECT_ROOT


def plot_history(history, output_dir):
    """Plot the aggregate metrics already recorded for each epoch."""
    for key, title, filename in (
        ("loss", "Loss", "loss.png"),
        ("f1", "F1 score", "f1.png"),
        ("pr_auc_average_precision", "Average precision", "average_precision.png"),
    ):
        fig, ax = plt.subplots()
        for split in ("train", "validation"):
            ax.plot(
                [epoch["epoch"] for epoch in history],
                [epoch[split][key] for epoch in history],
                label=split.capitalize(),
            )
        ax.set(
            xlabel="Epoch",
            ylabel=title,
            title=f"Training and validation {title.lower()}",
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / filename)
        plt.close(fig)


def threshold_metrics(labels, probabilities, threshold):
    labels = np.asarray(labels)
    predicted = np.asarray(probabilities) >= threshold
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn = int(np.sum(~predicted & (labels == 1)))
    tn = int(np.sum(~predicted & (labels == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": float(threshold), "precision": precision, "recall": recall,
            "f1": f1, "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def evaluate_predictions(labels, probabilities, output_dir):
    """Export aggregate metrics only; never export individual predictions."""
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    if (labels.ndim != 1 or not len(labels) or labels.shape != probabilities.shape
            or not np.isin(labels, [0, 1]).all()
            or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))):
        raise ValueError(
            "Expected nonempty binary labels and matching probabilities in [0, 1]"
        )

    ap = (
        float(average_precision_score(labels, probabilities))
        if np.any(labels == 1)
        else None
    )
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    fig, ax = plt.subplots()
    ax.plot(
        recall, precision, label=f"AP = {ap:.3f}" if ap is not None else "AP undefined"
    )
    ax.set(
        xlabel="Recall", ylabel="Precision", title="Validation precision-recall curve",
        xlim=(0, 1), ylim=(0, 1.05),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall.png")
    plt.close(fig)

    thresholds = np.linspace(0, 1, 101)
    curve = [
        threshold_metrics(labels, probabilities, threshold) for threshold in thresholds
    ]
    fig, ax = plt.subplots()
    for metric in ("precision", "recall", "f1"):
        ax.plot(thresholds, [row[metric] for row in curve], label=metric.capitalize())
    ax.set(xlabel="Classification threshold", ylabel="Score", ylim=(0, 1.05),
           title="Validation scores by threshold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "threshold_scores.png")
    plt.close(fig)

    comparison = [
        threshold_metrics(labels, probabilities, t)
        for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
    ]
    csv_path = output_dir / "threshold_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    at_half = comparison[3]
    matrix = [[at_half["tn"], at_half["fp"]], [at_half["fn"], at_half["tp"]]]
    fig, ax = plt.subplots()
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i][j]), ha="center", va="center",
                    color="white" if matrix[i][j] > np.max(matrix) / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted label", ylabel="True label",
           title="Validation confusion matrix (threshold 0.5)")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png")
    plt.close(fig)
    result = {"average_precision": ap, "confusion_matrix": matrix,
              "threshold_comparison": comparison, "threshold_curve": curve}
    (output_dir / "validation_metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    return result


def validation_predictions(checkpoint, device):
    """Rebuild the validation partition from the checkpoint configuration."""
    cfg = checkpoint["config"]
    if cfg.get("smoke_test", False):
        raise ValueError("Smoke checkpoints are not for full validation evaluation")

    def load(paths):
        resolved = [(PROJECT_ROOT / str(path)).resolve() for path in paths]
        if len(resolved) != len(set(resolved)):
            raise ValueError("Duplicate paths within a split")
        return load_windows(resolved, cfg["feature"], cfg["timezone"])

    if cfg["mode"] == "single_day":
        if cfg["validation_files"] or cfg["test_files"]:
            raise ValueError("Single-day mode uses train_files only")
        train, validation = chronological_split(
            load(cfg["train_files"]), cfg["validation_fraction"]
        )
    elif cfg["mode"] == "multi_day":
        train, validation = load(cfg["train_files"]), load(cfg["validation_files"])
        test = load(cfg["test_files"]) if cfg["test_files"] else None
        validate_days(train, validation, *([test] if test else []))
    else:
        raise ValueError("mode must be multi_day or single_day")

    stats = checkpoint["normalization"]
    dataset = WindowDataset(validation, stats["mean"], stats["std"], train[0][0].shape)
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False)
    model = build_model(
        cfg.get("model", "v1"), tuple(cfg["channels"]), cfg["dropout"]
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    labels, probabilities = [], []
    with torch.inference_mode():
        for spectra, batch_labels in loader:
            probabilities.extend(torch.sigmoid(model(spectra.to(device))).cpu().tolist())
            labels.extend(batch_labels.tolist())
    return labels, probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = PROJECT_ROOT / "outputs/cnn"
    parser.add_argument("--metrics", type=Path, default=default_root / "metrics.json")
    parser.add_argument("--checkpoint", type=Path, default=default_root / "best.pt")
    parser.add_argument("--output-dir", type=Path, default=default_root / "evaluation")
    parser.add_argument(
        "--inference",
        action="store_true",
        help="Evaluate the saved validation partition",
    )
    parser.add_argument(
        "--device", default="cpu", help="PyTorch inference device (default: cpu)"
    )
    args = parser.parse_args()
    device = resolve_device(args.device) if args.inference else None
    history = json.loads(args.metrics.read_text(encoding="utf-8"))["history"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_history(history, args.output_dir)
    if args.inference:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        labels, probabilities = validation_predictions(checkpoint, device)
        evaluate_predictions(labels, probabilities, args.output_dir)
    print(f"Evaluation saved to {args.output_dir}")


if __name__ == "__main__":
    main()
