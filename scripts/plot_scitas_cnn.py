"""Compare the minimum-validation-loss CNN checkpoints from four SCITAS runs."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
from matplotlib import pyplot as plt

MODELS = ("v1", "v2")
ELAPSED_SECONDS = {3: (106, 128), 12: (209, 262)}
PANELS = (
    ("loss", "Validation loss (lower is better)"),
    ("pr_auc_average_precision", "Average precision"),
    ("f1", "F1 at threshold 0.5"),
    ("elapsed", "Slurm elapsed time (seconds)"),
)


def load_selected_validation(root, model):
    path = root / model / "metrics.json"
    run = json.loads(path.read_text(encoding="utf-8"))
    history = run["history"]
    if (
        run["mode"] != "multi_day"
        or run["model"] != model
        or not history
        or [row["epoch"] for row in history] != list(range(1, run["epochs_ran"] + 1))
    ):
        raise ValueError(f"Invalid multi-day history: {path}")

    for row in history:
        validation = row["validation"]
        if not math.isfinite(validation["loss"]) or validation["loss"] < 0:
            raise ValueError(f"Invalid validation loss: {path}, epoch {row['epoch']}")
        for key in ("f1", "pr_auc_average_precision"):
            if not 0 <= validation[key] <= 1:
                raise ValueError(f"Invalid {key}: {path}, epoch {row['epoch']}")

    selected = min(history, key=lambda row: row["validation"]["loss"])
    if selected["epoch"] != run["best_epoch"]:
        raise ValueError(f"best_epoch does not match minimum validation loss: {path}")
    return selected["validation"]


def plot_comparison(runs, output):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), layout="constrained")
    fig.suptitle(
        "SCITAS: three vs. twelve training days\n"
        "Validation scores at the minimum-loss checkpoint",
        fontweight="bold",
    )
    for ax, (key, title) in zip(axes.flat, PANELS, strict=True):
        for days, offset, color in ((3, -0.19, "#176493"), (12, 0.19, "#a34a14")):
            positions = [i + offset for i in range(len(MODELS))]
            if key == "elapsed":
                values = ELAPSED_SECONDS[days]
                labels = [f"{s // 60}:{s % 60:02d}" for s in values]
            else:
                values = [runs[days, model][key] for model in MODELS]
                labels = [f"{value:.4f}" for value in values]
            bars = ax.bar(
                positions, values, width=0.34, color=color, label=f"{days} days"
            )
            ax.bar_label(bars, labels=labels, padding=3, fontsize=9)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xticks(range(len(MODELS)), [f"CNN {model}" for model in MODELS])
        ax.set_ylim(0, {"loss": 0.5, "elapsed": 320}.get(key, 1))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.12), ncol=2)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--three-day-root", type=Path, required=True)
    parser.add_argument("--twelve-day-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/models/figures/scitas-three-vs-twelve-days.png"),
    )
    args = parser.parse_args()
    runs = {
        (days, model): load_selected_validation(root, model)
        for days, root in ((3, args.three_day_root), (12, args.twelve_day_root))
        for model in MODELS
    }
    plot_comparison(runs, args.output)


if __name__ == "__main__":
    main()
