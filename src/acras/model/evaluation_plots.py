"""Plot confusion matrices and flyby coverage from evaluation results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


def plot_confusion_matrices(results: dict, output_path: str | Path) -> None:
    """Plot counts and row percentages overall and for each available station."""
    panels = [("Overall", results["metrics"])]
    for station, station_result in results.get("per_station", {}).items():
        panels.append((f"Station {station}", station_result["metrics"]))

    fig, axes = plt.subplots(
        1, len(panels),
        figsize=(4.3 * len(panels), 5.3),
        squeeze=False,
        constrained_layout=True,
    )
    fig.suptitle("Jet detection · Raw predictions", fontsize=16, fontweight="bold")

    for ax, (title, metrics) in zip(axes.flat, panels):
        counts = np.array([
            [metrics["tn"], metrics["fp"]],
            [metrics["fn"], metrics["tp"]],
        ])

        # Normalize each reference class so colors are comparable across stations.
        totals = counts.sum(axis=1, keepdims=True)
        rates = np.divide(
            counts, totals,
            out=np.full(counts.shape, np.nan),
            where=totals > 0,
        )
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)

        for (row, col), count in np.ndenumerate(counts):
            rate = rates[row, col]
            percent = f"{rate:.1%}" if np.isfinite(rate) else "N/A"
            ax.text(
                col, row, f"{count:,}\n{percent}",
                ha="center", va="center",
                fontsize=13, fontweight="semibold",
                color="white" if rate > 0.55 else "#172536",
            )

        ax.set_title(title, fontsize=13, pad=10)
        ax.set_xticks([0, 1], labels=["No jet", "Jet"])
        ax.set_yticks([0, 1], labels=["No jet", "Jet"])
        ax.set_ylabel("Reference")
        ax.tick_params(length=0)

        precision = metrics["precision"]
        recall = metrics["recall"]
        precision_text = f"{precision:.1%}" if precision is not None else "N/A"
        recall_text = f"{recall:.1%}" if recall is not None else "N/A"

        ax.set_xlabel(
            "Predicted\n\n"
            f"Precision {precision_text}   ·   Recall {recall_text}\n"
            f"FP with other aircraft: {metrics['fp_with_other_aircraft']:,}\n"
            f"TN with other aircraft: {metrics['tn_with_other_aircraft']:,}",
            linespacing=1.5,
        )

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_flyby_histograms(results: dict, output_path: str | Path) -> None:
    """Plot full, missed, and partial flyby coverage for each tolerance."""
    from matplotlib.ticker import MaxNLocator

    gaps = sorted(int(gap) for gap in results["tolerance_metrics"])
    if not gaps:
        raise ValueError("At least one tolerance is needed to plot flybys")

    # Ten coverage ranges: 0–10%, 10–20%, ..., 90–100%.
    edges = np.arange(0, 101, 10)
    centers = (edges[:-1] + edges[1:]) / 2
    bin_labels = [f"{low}–{high}%" for low, high in zip(edges[:-1], edges[1:])]

    fig, axes = plt.subplots(
        len(gaps), 1,
        figsize=(10, 3.1 * len(gaps) + 0.5),
        sharex=True, sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    fig.suptitle("How much of each flyby was detected?", fontsize=16, fontweight="bold")

    tallest_bar = 0
    for ax, gap in zip(axes.flat, gaps):
        coverage = []
        for flyby in results["flybys"]:
            values = flyby["detected_proportion"]
            coverage.append(values[gap] if gap in values else values[str(gap)])

        coverage = np.asarray(coverage, dtype=float)
        fully_detected = np.count_nonzero(coverage == 1)
        fully_missed = np.count_nonzero(coverage == 0)
        partial = coverage[(coverage > 0) & (coverage < 1)]

        ax.set_title(
            f"Tolerance {gap} s\n"
            f"Fully detected: {fully_detected:,}     "
            f"Fully missed: {fully_missed:,}     "
            f"Partially detected: {len(partial):,}",
            loc="left", fontsize=11, fontweight="semibold", linespacing=1.6, pad=9,
        )

        counts, _ = np.histogram(100 * partial, bins=edges)
        tallest_bar = max(tallest_bar, counts.max())
        bars = ax.bar(centers, counts, width=8.5, color="#397BA6")

        if len(partial):
            labels = [
                f"{count:,} ({count / len(partial):.0%})" if count else ""
                for count in counts
            ]
            ax.bar_label(bars, labels=labels, padding=3, fontsize=9)
        else:
            message = (
                "No partially detected flybys"
                if len(coverage) else "No flybys observed"
            )
            ax.text(
                0.5, 0.5, message, transform=ax.transAxes,
                ha="center", va="center", color="#687481",
            )

        ax.set_ylabel("Flybys")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelbottom=True, length=0)

    # A shared linear scale makes bar heights comparable across tolerances.
    bottom = axes[-1, 0]
    bottom.set_xlim(0, 100)
    bottom.set_ylim(0, max(1, tallest_bar * 1.25))
    bottom.set_xticks(centers, labels=bin_labels, fontsize=9)
    bottom.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    bottom.set_xlabel("Percentage of observed flyby seconds detected", labelpad=8)

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_engine_type_errors(results: dict, output_path: str | Path) -> None:
    """Plot false-positive and true-negative seconds by nearby engine type."""
    from matplotlib.ticker import MaxNLocator

    # Gap 0 uses raw predictions. JSON stores the key as "0".
    by_gap = results["engine_type_counts"]
    counts = by_gap[0] if 0 in by_gap else by_gap["0"]

    fp = counts["fp"]
    tn = counts["tn"]
    engines = sorted(set(fp) | set(tn), key=str)
    labels = [
        "Unknown" if engine in (None, "", "-", "null") else str(engine)
        for engine in engines
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, max(3.5, 2 + 0.5 * len(engines))),
        constrained_layout=True,
    )
    fig.suptitle(
        "What engine types were nearby when no jet was recorded?",
        fontsize=15, fontweight="bold",
    )

    panels = [
        (axes[0], fp, "False positives", "Model predicted jet", "#C46A3B"),
        (axes[1], tn, "True negatives", "Model predicted no jet", "#397BA6"),
    ]

    for ax, data, title, subtitle, color in panels:
        values = [data.get(engine, 0) for engine in engines]
        bars = ax.barh(range(len(engines)), values, height=0.65, color=color)
        ax.bar_label(bars, labels=[f"{value:,}" for value in values], padding=5)

        ax.set_title(f"{title}\n{subtitle}", fontsize=12, pad=10)
        ax.set_xlabel("Number of seconds")
        ax.set_ylabel("Nearby engine type")
        ax.set_yticks(range(len(engines)), labels=labels)
        ax.invert_yaxis()

        ax.set_xlim(0, max(1, max(values, default=0) * 1.25))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)

        if not engines:
            ax.text(0.5, 0.5, "No engine observations", transform=ax.transAxes,
                    ha="center", va="center")

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_distance_errors(
    results: dict, output_path: str | Path, tolerance_seconds: int = 0
) -> None:
    """Plot FP/FN counts and error rates by closest tracked-aircraft distance."""
    data = results["distance_histograms"]
    by_gap = data["by_tolerance"]
    histogram = (
        by_gap[tolerance_seconds] if tolerance_seconds in by_gap
        else by_gap[str(tolerance_seconds)]
    )
    edges = data["bin_edges_m"]
    labels = [
        f"{left / 1000:g}–{right / 1000:g}"
        for left, right in zip(edges, edges[1:])
    ] + [f"≥{edges[-1] / 1000:g}"]
    x = np.arange(len(labels))
    counts = histogram["counts"]
    fig, axes = plt.subplots(
        2, 2, figsize=(15, 9), sharex=True, constrained_layout=True
    )
    fig.suptitle(
        f"Errors by closest tracked-aircraft distance · tolerance {tolerance_seconds}s"
    )
    for row, (error, correct, title) in enumerate([
        ("fn", "tp", "False negatives"), ("fp", "tn", "False positives")
    ]):
        errors = np.asarray(counts[error])
        totals = errors + np.asarray(counts[correct])
        rates = np.divide(
            errors, totals, out=np.full(len(edges), np.nan), where=totals > 0
        )
        axes[row, 0].bar(x, errors, color="#C46A3B")
        axes[row, 0].set_title(
            f"{title}: count (distance unavailable: {histogram['unavailable'][error]})"
        )
        axes[row, 0].set_ylabel("Station-windows")
        bars = axes[row, 1].bar(x, rates, color="#397BA6")
        axes[row, 1].bar_label(
            bars, labels=[f"n={n}" if n else "" for n in totals], fontsize=7,
            rotation=90, padding=2,
        )
        axes[row, 1].set_title(f"{title}: error rate")
        axes[row, 1].yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axes[row, 1].set_ylim(0, 1.2)
        axes[row, 1].set_ylabel("Errors / eligible windows")
        for ax in axes[row]:
            ax.set_xticks(x, labels=labels, rotation=60, ha="right")
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            for radius, color in [
                (data["radius_m"], "#C46A3B"),
                (data["false_positive_radius_m"], "#397BA6"),
            ]:
                ax.axvline(edges.index(radius) - 0.5, color=color, linestyle="--")
    for ax in axes[-1]:
        ax.set_xlabel("Closest tracked-aircraft distance (km)")
    fig.text(
        0.5, 0.005, "Dashed lines: detection radius (orange), exclusion radius (blue)",
        ha="center", fontsize=9,
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
