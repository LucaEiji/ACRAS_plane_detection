"""Plot aggregate SCITAS learning curves without loading checkpoints."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
from matplotlib import pyplot as plt

STYLES = {
    "v1": {"color": "#1565a9", "marker": "o", "linestyle": "-"},
    "v2": {"color": "#b44a00", "marker": "s", "linestyle": "--"},
}


def load_history(root, model):
    run = json.loads((root / model / "metrics.json").read_text(encoding="utf-8"))
    history = run["history"]
    epochs = [row["epoch"] for row in history]
    if (
        run["model"] != model
        or run["mode"] != "multi_day"
        or not history
        or epochs != list(range(1, run["epochs_ran"] + 1))
    ):
        raise ValueError(f"Invalid multi-day history for {model}")

    for row in history:
        for loss in (row["train"]["loss"], row["validation"]["loss"]):
            if not math.isfinite(loss) or loss < 0:
                raise ValueError(f"Invalid loss for {model} at epoch {row['epoch']}")
        for key in ("f1", "pr_auc_average_precision"):
            if not 0 <= row["validation"][key] <= 1:
                raise ValueError(f"Invalid {key} for {model} at epoch {row['epoch']}")

    best = min(history, key=lambda row: row["validation"]["loss"])
    if best["epoch"] != run["best_epoch"]:
        raise ValueError(
            f"Best epoch does not match minimum validation loss for {model}"
        )
    return run


def plot_panels(runs, path, title, panels):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7), layout="constrained")
    fig.suptitle(title, fontweight="bold")
    ticks = sorted({row["epoch"] for run in runs.values() for row in run["history"]})
    for ax, (split, key, label) in zip(axes, panels):
        for model, run in runs.items():
            history = run["history"]
            epochs = [row["epoch"] for row in history]
            values = [row[split][key] for row in history]
            style = STYLES[model]
            ax.plot(
                epochs,
                values,
                **style,
                markersize=4,
                linewidth=1.8,
                label=f"CNN {model}",
            )
            best = run["best_epoch"]
            ax.scatter(
                best,
                values[epochs.index(best)],
                s=68,
                facecolors="white",
                edgecolors=style["color"],
                linewidths=1.8,
                zorder=4,
            )
        ax.set(xlabel="Epoch", ylabel=label, xticks=ticks)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Directory with v1/v2 histories"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    runs = {model: load_history(args.root, model) for model in STYLES}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_panels(
        runs,
        args.output_dir / "scitas-loss.png",
        "Training and validation loss",
        [("train", "loss", "Training loss"), ("validation", "loss", "Validation loss")],
    )
    plot_panels(
        runs,
        args.output_dir / "scitas-validation-scores.png",
        "Validation scores",
        [
            ("validation", "f1", "F1 at threshold 0.5"),
            ("validation", "pr_auc_average_precision", "Average precision"),
        ],
    )


if __name__ == "__main__":
    main()
