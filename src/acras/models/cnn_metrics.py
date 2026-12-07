"""Binary classification and error metrics for CNN runs."""

from itertools import combinations

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

REPORT_THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


def binary_counts(labels, predicted):
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn = int(np.sum(~predicted & (labels == 1)))
    tn = int(np.sum(~predicted & (labels == 0)))
    return tn, fp, fn, tp


def precision_recall_f1(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def classification_metrics(labels, scores):
    """Score logits at zero; average precision is undefined without positives."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores)
    tn, fp, fn, tp = binary_counts(labels, scores >= 0)
    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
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


def threshold_metrics(labels, probabilities, threshold, *, logits=None):
    # On the SCITAS path use logits at 0.5: sigmoid can round to exactly 0.5.
    if logits is not None and threshold == 0.5:
        predicted = np.asarray(logits) >= 0
    else:
        predicted = np.asarray(probabilities) >= threshold
    tn, fp, fn, tp = binary_counts(np.asarray(labels), predicted)
    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def probability_metrics(labels, probabilities):
    """Compute the aggregate metrics for the single-checkpoint evaluation."""
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    if (
        labels.ndim != 1
        or not len(labels)
        or labels.shape != probabilities.shape
        or not np.isin(labels, [0, 1]).all()
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise ValueError(
            "Expected nonempty binary labels and matching probabilities in [0, 1]"
        )

    # Keep the sklearn AP calculation for probability reports, including rounding.
    ap = (
        float(average_precision_score(labels, probabilities))
        if np.any(labels == 1)
        else None
    )
    curve = [
        threshold_metrics(labels, probabilities, t) for t in np.linspace(0, 1, 101)
    ]
    comparison = [
        threshold_metrics(labels, probabilities, t) for t in REPORT_THRESHOLDS
    ]
    at_half = comparison[3]
    return {
        "average_precision": ap,
        "confusion_matrix": [
            [at_half["tn"], at_half["fp"]],
            [at_half["fn"], at_half["tp"]],
        ],
        "threshold_comparison": comparison,
        "threshold_curve": curve,
    }


def error_overlap(frame, names):
    """Count per-window errors, pairwise overlap and changes between profiles."""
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
                pairs.append(
                    (
                        scope,
                        kind,
                        names[i],
                        names[j],
                        shared,
                        union,
                        shared / union if union else None,
                    )
                )
            if names[i].split("_")[0] == names[j].split("_")[0]:
                left, right = errors[labels == label][:, [i, j]].T
                shared = int((left & right).sum())
                changes.append(
                    (
                        kind,
                        names[i],
                        names[j],
                        shared,
                        int((left & ~right).sum()),
                        int((~left & right).sum()),
                        int((~left & ~right).sum()),
                    )
                )
    votes = errors.sum(axis=1)
    counts_by_kind = {
        kind: np.bincount(votes[labels == label], minlength=len(names) + 1)
        for label, kind in ((0, "FP"), (1, "FN"))
    }
    marked = frame.with_columns(
        pl.Series("models_wrong", votes),
        *(pl.Series(f"wrong_{name}", errors[:, i]) for i, name in enumerate(names)),
    )
    return marked, pairs, changes, counts_by_kind


def error_rates_by(frame, names, keys):
    """Tabulate error counts and rates for each group of windows and model."""
    records = []
    for key, group in sorted(frame.group_by(*keys)):
        labels = group["label"].to_numpy()
        for name in names:
            predicted = group[f"logit_{name}"].to_numpy() >= 0
            tn, fp, fn, tp = binary_counts(labels, predicted)
            n_neg, n_pos = tn + fp, tp + fn
            records.append(
                (
                    *key,
                    name,
                    n_neg,
                    n_pos,
                    fp,
                    fn,
                    fp / n_neg if n_neg else None,
                    fn / n_pos if n_pos else None,
                )
            )
    fields = [*keys, "model", "n_negative", "n_positive", "fp", "fn", "fpr", "fnr"]
    return pl.DataFrame(records, schema=fields, orient="row")
