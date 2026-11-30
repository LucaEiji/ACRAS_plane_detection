"""Evaluate matched CNN v1/v2 runs and plot aggregate validation comparisons."""

import argparse
import csv
import json
from pathlib import Path

import torch
from evaluate_cnn import evaluate_predictions, plot_history, plt, validation_predictions
from sklearn.metrics import precision_recall_curve
from train_cnn import EarlyStopping, resolve_device

from acras.paths import PROJECT_ROOT


def plot_comparison(runs, output_dir):
    for filename, xlabel, ylabel, series in (
        ("validation_loss.png", "Epoch", "Validation loss", "loss"),
        ("precision_recall.png", "Recall", "Precision", "pr"),
        ("threshold_f1.png", "Classification threshold", "Validation F1", "f1"),
    ):
        fig, ax = plt.subplots()
        for version, run in runs.items():
            name = f"CNN {version}"
            if series == "loss":
                x = [row["epoch"] for row in run["history"]]
                y = [row["validation"]["loss"] for row in run["history"]]
                epoch = run["checkpoint"]["epoch"]
                line, = ax.plot(x, y, label=name)
                ax.scatter(epoch, run["checkpoint"]["validation_loss"], zorder=3,
                           color=line.get_color())
                continue
            if series == "pr":
                y, x, _ = precision_recall_curve(run["labels"], run["probabilities"])
                ap = run["metrics"]["average_precision"]
                name += f" (AP={ap:.3f})" if ap is not None else " (AP undefined)"
            else:
                curve = run["metrics"]["threshold_curve"]
                x = [row["threshold"] for row in curve]
                y = [row["f1"] for row in curve]
            ax.plot(x, y, label=name)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / filename)
        plt.close(fig)


def validate_history(history, checkpoint, directory):
    config = checkpoint["config"]
    max_epochs = config["epochs"]
    if not 1 <= len(history) <= max_epochs:
        raise ValueError(f"Invalid history length in {directory}")
    stopping = EarlyStopping(
        config.get("early_stopping_patience", 0),
        config.get("early_stopping_min_delta", 0.0),
    )
    should_stop = False
    for epoch, row in enumerate(history, 1):
        if row["epoch"] != epoch:
            raise ValueError(f"Nonconsecutive history epochs in {directory}")
        should_stop = stopping.update(row["validation"]["loss"])
        if should_stop and epoch < len(history):
            raise ValueError(f"History continued past early stopping in {directory}")
    if len(history) < max_epochs and not should_stop:
        raise ValueError(f"History ended before early stopping in {directory}")
    best = min(history, key=lambda row: row["validation"]["loss"])
    if (
        best["epoch"] != checkpoint["epoch"]
        or best["validation"]["loss"] != checkpoint["validation_loss"]
    ):
        raise ValueError(f"History does not match checkpoint in {directory}")


def compare(root, device):
    runs = {}
    for version in ("v1", "v2"):
        directory = root / version
        checkpoint = torch.load(
            directory / "best.pt", map_location="cpu", weights_only=True
        )
        metrics_path = directory / "metrics.json"
        history = json.loads(metrics_path.read_text(encoding="utf-8"))["history"]
        config = checkpoint["config"]
        if config.get("model", "v1") != version:
            raise ValueError(f"Expected a {version} checkpoint in {directory}")
        validate_history(history, checkpoint, directory)
        runs[version] = {"checkpoint": checkpoint, "history": history}

    def settings(version):
        checkpoint = runs[version]["checkpoint"]
        config = {key: value for key, value in checkpoint["config"].items()
                  if key not in ("model", "channels", "output_dir")}
        return config, checkpoint["normalization"]

    if settings("v1") != settings("v2"):
        raise ValueError("CNN comparison requires matching settings and normalization")

    rows = []
    for version, run in runs.items():
        checkpoint = run["checkpoint"]
        labels, probabilities = validation_predictions(checkpoint, device)
        if version == "v2" and labels != runs["v1"]["labels"]:
            raise ValueError("Expected the same validation labels in the same order")
        output_dir = root / version / "evaluation"
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_history(run["history"], output_dir)
        metrics = evaluate_predictions(labels, probabilities, output_dir)
        run.update(labels=labels, probabilities=probabilities, metrics=metrics)
        epochs_ran = len(run["history"])
        for scores in metrics["threshold_comparison"]:
            rows.append(
                {
                    "model": version,
                    "best_epoch": checkpoint["epoch"],
                    "epochs_ran": epochs_ran,
                    "stopped_early": epochs_ran < checkpoint["config"]["epochs"],
                    "validation_loss": checkpoint["validation_loss"],
                    "average_precision": metrics["average_precision"],
                    **scores,
                }
            )

    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    plot_comparison(runs, figures)
    with (root / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=PROJECT_ROOT / "outputs/cnn_comparison"
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    compare(args.root, resolve_device(args.device))
    print(f"Comparison saved to {args.root}")
