"""Plot CNN training history and optionally evaluate its validation partition."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.utils.data import DataLoader
from train_cnn import (
    WindowDataset,
    chronological_split,
    classification_metrics,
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


SCITAS_DATES = ("2026-03-23", "2026-09-21")
SCITAS_ZONE = "Europe/Zurich"
SCITAS_TOTALS = (11489, 2471)


def load_scitas_runs(roots, device):
    runs = {}
    for days, root in zip((3, 12), roots, strict=True):
        for version in ("v1", "v2"):
            folder = root / version
            history = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            best = min(history["history"], key=lambda row: row["validation"]["loss"])
            checkpoint = torch.load(
                folder / "best.pt", map_location="cpu", weights_only=True
            )
            cfg = checkpoint["config"]
            validation_paths = [Path(p) for p in cfg["validation_files"]]
            if (
                cfg["mode"] != "multi_day"
                or cfg.get("smoke_test", False)
                or cfg.get("model", "v1") != version
                or history["model"] != version
                or len(cfg["train_files"]) != days
                or cfg["timezone"] != SCITAS_ZONE
                or cfg["feature"] != "lf_spectrogram"
                or sorted(p.name for p in validation_paths)
                != [f"{day}.parquet" for day in SCITAS_DATES]
                or len({p.parent for p in validation_paths}) != 1
                or {Path(p).stem for p in cfg["train_files"]} & set(SCITAS_DATES)
                or checkpoint["epoch"] != history["best_epoch"]
                or checkpoint["epoch"] != best["epoch"]
                or not np.isclose(
                    checkpoint["validation_loss"], best["validation"]["loss"]
                )
            ):
                raise ValueError(f"Checkpoint and run configuration mismatch: {folder}")
            norm = checkpoint["normalization"]
            if not np.isfinite([norm["mean"], norm["std"]]).all() or norm["std"] <= 0:
                raise ValueError(f"Invalid saved normalization: {folder}")
            model = build_model(version, tuple(cfg["channels"]), cfg["dropout"])
            model.load_state_dict(checkpoint["model_state_dict"])
            runs[f"{version}_{days}d"] = (model.to(device).eval(), norm, cfg, best)
    return runs


def scitas_window_scores(runs, validation_dir, device):
    """Score all models in the same row order and retain a stable station/time key."""
    days = []
    zone = ZoneInfo(SCITAS_ZONE)
    for day in SCITAS_DATES:
        path = validation_dir / f"{day}.parquet"
        metadata = pl.read_parquet(
            path, columns=["station_id", "window_start", "window_end", "label"]
        ).with_row_index("row_in_file")
        rows = load_windows([path], "lf_spectrogram", SCITAS_ZONE)
        keys = metadata.select("station_id", "window_start", "window_end", "label")
        aligned = zip(keys.iter_rows(), rows, strict=True)
        if metadata.height != len(rows) or any(
            station is None
            or (label, start, end) != row[1:4]
            or row[4].isoformat() != day
            or row[0].shape != (30, 801)
            for (station, start, end, label), row in aligned
        ):
            raise ValueError(f"Unexpected window metadata or spectrogram shape: {path}")
        if metadata.select("station_id", "window_start").is_duplicated().any():
            raise ValueError(f"Duplicate station/time key: {path}")
        metadata = metadata.with_columns(
            pl.lit(day).alias("day"),
            pl.col("window_start").dt.convert_time_zone(zone.key).alias("local_start"),
        ).with_columns(pl.col("local_start").dt.hour().alias("hour"))
        for name, (model, norm, cfg, _) in runs.items():
            dataset = WindowDataset(rows, norm["mean"], norm["std"], (30, 801))
            loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False)
            with torch.inference_mode():
                logits = torch.cat([model(x.to(device)).cpu() for x, _ in loader])
            if logits.shape != (len(rows),) or not torch.isfinite(logits).all():
                raise ValueError(f"Invalid predictions: {name}, {day}")
            metadata = metadata.with_columns(
                pl.Series(f"p_{name}", logits.sigmoid().numpy()),
                pl.Series(f"logit_{name}", logits.numpy()),
            )
        days.append(metadata)
        del rows, dataset, loader
    frame = pl.concat(days).sort("local_start", "station_id")
    if (frame.height, frame["label"].sum()) != SCITAS_TOTALS:
        raise ValueError("Validation window/positive counts differ from SCITAS history")
    return frame


def write_error_summary(frame, names, output):
    labels = frame["label"].to_numpy()
    logits = frame.select([f"logit_{name}" for name in names]).to_numpy()
    errors = (logits >= 0) != labels[:, None]
    dates = frame["day"].to_numpy()
    scopes = [("all", np.ones(len(labels), dtype=bool))]
    scopes.extend((day, dates == day) for day in sorted(set(dates)))
    pairs, changes = [], []
    for i, j in combinations(range(len(names)), 2):
        for label, kind in ((0, "FP"), (1, "FN")):
            for scope, mask in scopes:
                left, right = errors[mask & (labels == label)][:, [i, j]].T
                shared = int((left & right).sum())
                union = int((left | right).sum())
                pairs.append((scope, kind, names[i], names[j], shared, union,
                              shared / union if union else None))
            if names[i].split("_")[0] == names[j].split("_")[0]:
                left, right = errors[labels == label][:, [i, j]].T
                shared = int((left & right).sum())
                changes.append((kind, names[i], names[j], shared,
                                int((left & ~right).sum()), int((~left & right).sum()),
                                int((~left & ~right).sum())))
    pl.DataFrame(
        pairs,
        schema=["day", "error", "model_a", "model_b", "both", "either", "jaccard"],
        orient="row",
    ).write_csv(output / "overlap.csv")
    pl.DataFrame(changes, schema=["error", "3_day", "12_day", "both_wrong", "corrected",
                                "introduced", "both_correct"], orient="row").write_csv(
        output / "paired_changes.csv"
    )
    votes = errors.sum(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    counts = []
    for ax, (label, kind) in zip(axes, ((0, "FP"), (1, "FN")), strict=True):
        n = np.bincount(votes[labels == label], minlength=len(names) + 1)
        counts.extend((kind, i, int(count)) for i, count in enumerate(n))
        ax.bar_label(ax.bar(range(len(n)), n), padding=3)
        ax.set(title=kind, xlabel="Models wrong on the same window", ylabel="Windows",
               xticks=range(len(n)), ylim=(0, max(n) * 1.15))
    fig.savefig(output / "shared_errors.png", dpi=150)
    plt.close(fig)
    pl.DataFrame(
        counts, schema=["error", "models_wrong", "windows"], orient="row"
    ).write_csv(output / "shared_errors.csv")
    return frame.with_columns(
        pl.Series("models_wrong", votes),
        *(pl.Series(f"wrong_{name}", errors[:, i]) for i, name in enumerate(names)),
    )


def write_error_strata(frame, names, output):
    for keys in (("station_id",), ("day",), ("hour",), ("day", "station_id", "hour")):
        records = []
        for key, group in sorted(frame.group_by(*keys)):
            for name in names:
                # At 0.5 use logits, as in training (sigmoid may round to 0.5).
                row = classification_metrics(group["label"], group[f"logit_{name}"])
                (tn, fp), (fn, tp) = row["confusion_matrix"]
                n_neg, n_pos = tn + fp, tp + fn
                records.append((*key, name, n_neg, n_pos, fp, fn,
                                fp / n_neg if n_neg else None,
                                fn / n_pos if n_pos else None))
        fields = [*keys, "model", "n_negative", "n_positive", "fp", "fn", "fpr", "fnr"]
        table = pl.DataFrame(records, schema=fields, orient="row")
        table.write_csv(output / f"errors_by_{'_'.join(keys)}.csv")
    strata = sorted(set(frame.select("day", "station_id").rows()))
    station_alias = {
        station: chr(ord("A") + i)
        for i, station in enumerate(sorted({station for _, station in strata}))
    }
    fig, axes = plt.subplots(len(strata), 2, figsize=(12, 2.1 * len(strata)),
                             squeeze=False, layout="constrained")
    for axs, (day, station) in zip(axes, strata, strict=True):
        subset = table.filter(day=day, station_id=station)
        for ax, (metric, support) in zip(
            axs, (("fpr", "n_negative"), ("fnr", "n_positive")), strict=True
        ):
            grid = np.full((len(names), 24), np.nan)
            cells = subset.select("hour", "model", support, metric)
            for hour, model, n, rate in cells.iter_rows():
                if n >= 20:
                    grid[names.index(model), hour] = rate
            image = ax.imshow(grid, aspect="auto", cmap="viridis", vmin=0, vmax=1)
            ax.set(
                title=f"{day} / Station {station_alias[station]} / {metric.upper()}",
                xticks=range(0, 24, 2),
                yticks=range(len(names)),
                yticklabels=names,
            )
            ax.set_facecolor("#dddddd")
    fig.suptitle("Proxy errors by local hour (gray: fewer than 20 relevant labels)")
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Error rate")
    fig.savefig(output / "hourly_errors.png", dpi=150)
    plt.close(fig)


def write_error_examples(frame, names, validation_dir, output):
    examples = []
    confidence = pl.min_horizontal(*(abs(pl.col(f"p_{name}") - 0.5) for name in names))
    for label, kind in ((0, "FP"), (1, "FN")):
        group = frame.filter(pl.col("label") == label)
        most_wrong = group["models_wrong"].max()
        categories = [(0, f"All correct, proxy {label}")]
        if most_wrong:
            caption = f"{kind} for {most_wrong}/{len(names)} CNNs"
            categories.append((most_wrong, caption))
        for count, caption in categories:
            chosen = group.filter(pl.col("models_wrong") == count).sort(
                confidence, descending=True, maintain_order=True
            ).head(1)
            if chosen.height:
                examples.append((caption, chosen.row(0, named=True)))
        mixed = group.filter(pl.col("models_wrong").is_between(1, len(names) - 1))
        chosen = mixed.sort(confidence, maintain_order=True).head(1)
        if chosen.height:
            examples.append((f"Disagreement near threshold, proxy {label}",
                             chosen.row(0, named=True)))
    pl.DataFrame([dict(example=kind, **row) for kind, row in examples]).write_csv(
        output / "examples.csv"
    )
    spectra = {}
    for day in sorted({row["day"] for _, row in examples}):
        indices = [row["row_in_file"] for _, row in examples if row["day"] == day]
        source = pl.read_parquet(
            validation_dir / f"{day}.parquet", columns=["lf_spectrogram"]
        )
        for index in indices:
            stored = source.item(index, 0).to_list()
            spectra[day, index] = np.asarray(stored, dtype=np.float32)
        del source
    flattened = np.concatenate([s.ravel() for s in spectra.values()])
    low, high = np.quantile(flattened, [0.02, 0.98])
    fig, axes = plt.subplots(len(examples), 1, figsize=(9, 2.1 * len(examples)),
                             layout="constrained", squeeze=False)
    for ax, (caption, row) in zip(axes.flat, examples, strict=True):
        stamp = row["local_start"].strftime("%Y-%m-%d %H:%M:%S %z")
        scores = "  ".join(f"{name}={row[f'p_{name}']:.3f}" for name in names)
        image = ax.imshow(spectra[row["day"], row["row_in_file"]].T, origin="lower",
                          aspect="auto", vmin=low, vmax=high, interpolation="nearest")
        ax.set(title=f"{caption} | {stamp} | station {row['station_id']}\n{scores}",
               ylabel="Frequency bin", xlabel="Time frame (1 s)")
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Stored intensity (P2–P98)")
    fig.savefig(output / "spectrogram_examples.png", dpi=150)
    plt.close(fig)


def compare_scitas_windows(roots, validation_dir, output, device):
    runs = load_scitas_runs(roots, device)
    frame = scitas_window_scores(runs, validation_dir, device)
    check, sweep = {}, []
    for name, (_, _, _, best) in runs.items():
        expected = best["validation"]["confusion_matrix"]
        actual = classification_metrics(frame["label"], frame[f"logit_{name}"])
        check[name] = {"epoch": best["epoch"], "expected_matrix": expected,
                       "observed": actual}
        if expected != actual["confusion_matrix"]:
            print(f"WARNING: {name} confusion matrix differs from the saved history.")
        for threshold in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            scores = (frame[f"p_{name}"] if threshold != 0.5 else
                      (frame[f"logit_{name}"] >= 0).cast(pl.Float32))
            row = threshold_metrics(frame["label"], scores, threshold)
            sweep.append(dict(model=name, **row))
    output.mkdir(parents=True, exist_ok=False)
    (output / "reproduction.json").write_text(
        json.dumps(check, indent=2), encoding="utf-8"
    )
    pl.DataFrame(sweep).write_csv(output / "threshold_comparison.csv")
    names = list(runs)
    frame = write_error_summary(frame, names, output)
    frame.filter(pl.col("models_wrong") > 0).write_csv(output / "error_windows.csv")
    write_error_strata(frame, names, output)
    write_error_examples(frame, names, validation_dir, output)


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
    parser.add_argument(
        "--compare-scitas", nargs=2, type=Path, metavar=("3D_ROOT", "12D_ROOT")
    )
    parser.add_argument("--validation-dir", type=Path, help="Original validation data")
    args = parser.parse_args()
    if args.compare_scitas:
        if (
            args.inference
            or not args.validation_dir
            or args.output_dir == default_root / "evaluation"
        ):
            parser.error("SCITAS mode needs --validation-dir and a new --output-dir")
        if args.output_dir.exists():
            parser.error("SCITAS comparison requires a new output directory")
        compare_scitas_windows(
            args.compare_scitas, args.validation_dir, args.output_dir,
            resolve_device(args.device),
        )
        print(f"SCITAS comparison saved to {args.output_dir}")
        return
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
