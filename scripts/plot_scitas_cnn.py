"""Plot CNN training histories, evaluation metrics and SCITAS results."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import precision_recall_curve

MODELS = ("v1", "v2")
ELAPSED_SECONDS = {3: (106, 128), 12: (209, 262)}
PANELS = (
    ("loss", "Validation loss (lower is better)"),
    ("pr_auc_average_precision", "Average precision"),
    ("f1", "F1 at threshold 0.5"),
    ("elapsed", "Slurm elapsed time (seconds)"),
)


def plot_history(history, output_dir):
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


def plot_precision_recall(labels, probabilities, ap, output_dir):
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    fig, ax = plt.subplots()
    ax.plot(
        recall, precision, label=f"AP = {ap:.3f}" if ap is not None else "AP undefined"
    )
    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Validation precision-recall curve",
        xlim=(0, 1),
        ylim=(0, 1.05),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall.png")
    plt.close(fig)


def plot_threshold_scores(curve, output_dir):
    fig, ax = plt.subplots()
    thresholds = [row["threshold"] for row in curve]
    for metric in ("precision", "recall", "f1"):
        ax.plot(thresholds, [row[metric] for row in curve], label=metric.capitalize())
    ax.set(
        xlabel="Classification threshold",
        ylabel="Score",
        ylim=(0, 1.05),
        title="Validation scores by threshold",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "threshold_scores.png")
    plt.close(fig)


def plot_confusion_matrix(matrix, output_dir):
    fig, ax = plt.subplots()
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            ax.text(
                j,
                i,
                str(count),
                ha="center",
                va="center",
                color="white" if count > np.max(matrix) / 2 else "black",
            )
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xlabel="Predicted label",
        ylabel="True label",
        title="Validation confusion matrix (threshold 0.5)",
    )
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png")
    plt.close(fig)


def plot_matched_runs(runs, output_dir):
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
                selected = run["checkpoint"]
                (line,) = ax.plot(x, y, label=name)
                ax.scatter(
                    selected["epoch"],
                    selected["validation_loss"],
                    zorder=3,
                    color=line.get_color(),
                )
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


def plot_shared_errors(counts_by_kind, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, (kind, counts) in zip(axes, counts_by_kind.items(), strict=True):
        ax.bar_label(ax.bar(range(len(counts)), counts), padding=3)
        ax.set(
            title=kind,
            xlabel="Models wrong on the same window",
            ylabel="Windows",
            xticks=range(len(counts)),
            ylim=(0, max(counts) * 1.15),
        )
    fig.savefig(output_dir / "shared_errors.png", dpi=150)
    plt.close(fig)


def plot_hourly_errors(table, names, output_dir):
    strata = sorted(set(table.select("day", "station_id").rows()))
    if not strata:
        return
    station_alias = {
        station: chr(ord("A") + i)
        for i, station in enumerate(sorted({station for _, station in strata}))
    }
    fig, axes = plt.subplots(
        len(strata),
        2,
        figsize=(12, 2.1 * len(strata)),
        squeeze=False,
        layout="constrained",
    )
    for axs, (day, station) in zip(axes, strata, strict=True):
        subset = table.filter(day=day, station_id=station)
        for ax, (metric, support) in zip(
            axs, (("fpr", "n_negative"), ("fnr", "n_positive")), strict=True
        ):
            grid = np.full((len(names), 24), np.nan)
            for hour, model, n, rate in subset.select(
                "hour", "model", support, metric
            ).iter_rows():
                if n >= 20:
                    grid[names.index(model), hour] = rate
            ax.imshow(grid, aspect="auto", cmap="viridis", vmin=0, vmax=1)
            ax.set(
                title=f"{day} / Station {station_alias[station]} / {metric.upper()}",
                xticks=range(0, 24, 2),
                yticks=range(len(names)),
                yticklabels=names,
            )
            ax.set_facecolor("#dddddd")
    fig.suptitle("Proxy errors by local hour (gray: fewer than 20 relevant labels)")
    fig.colorbar(axes[0, 0].images[0], ax=axes.ravel().tolist(), label="Error rate")
    fig.savefig(output_dir / "hourly_errors.png", dpi=150)
    plt.close(fig)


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


def plot_scitas_comparison(runs, output):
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
    plot_scitas_comparison(runs, args.output)


if __name__ == "__main__":
    main()
