# SCITAS results: three vs. twelve training days

For both CNNs, training on twelve days improved validation loss, average
precision, and F1 at the selected checkpoint. The three-day jobs took about half
as long. CNN v2 had the higher F1 on three days; CNN v1 had the higher F1 on
twelve days.

## Setup and verification

The [three-day profile](README.md#scitas-three-day-gpu-experiment) uses
2025-11-16, 2026-04-16, and 2026-10-16, a subset of the
[twelve-day profile](README.md#training). The metric histories account for
16,733 and 67,565 training windows, respectively. The profiles use the same
validation dates (2026-03-23 and 2026-09-21); all four histories report
11,489 validation windows, including 2,471 proxy positives (21.5%).

In each `metrics.json`, the recorded `best_epoch` matches the epoch with the
lowest validation loss. The table and figure use the validation metrics from
that epoch, not the peak F1 from the training run. All four runs stopped early,
three epochs after their selected epoch.

## Results at the selected checkpoints

Precision, recall, F1, and accuracy use a probability threshold of 0.5.
Average precision (AP) summarizes ranking across thresholds. Slurm elapsed
time covers the entire job, including the epochs after the selected checkpoint.

| Training days | Model | Selected epoch / epochs run | Loss ↓ | AP ↑ | Precision ↑ | Recall ↑ | F1 ↑ | Accuracy ↑ | Slurm elapsed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | CNN v1 | 2 / 5 | 0.3800 | 0.6590 | 0.7028 | 0.4622 | 0.5576 | 0.8423 | 1 min 46 s |
| 3 | CNN v2 | 6 / 9 | 0.3742 | 0.6835 | 0.7705 | 0.4444 | 0.5637 | 0.8520 | 2 min 08 s |
| 12 | CNN v1 | 4 / 7 | 0.3538 | 0.7104 | 0.6861 | 0.5289 | 0.5973 | 0.8466 | 3 min 29 s |
| 12 | CNN v2 | 4 / 7 | 0.3593 | 0.6923 | 0.7779 | 0.4593 | 0.5776 | 0.8555 | 4 min 22 s |

From three to twelve days, F1 rose by 0.0397 for v1 and 0.0140 for v2. On
twelve days, v2 had higher precision but lower recall than v1. The three-day
jobs reduced elapsed time by 49% for v1 and 51% for v2 relative to their
twelve-day counterparts.

![Validation loss, average precision, F1 at 0.5, and Slurm elapsed time for both CNNs trained on three or twelve days](figures/scitas-three-vs-twelve-days.png)

Regenerate the figure from the four local `metrics.json` files in an
environment with Matplotlib installed:

```bash
python scripts/plot_scitas_cnn.py --three-day-root outputs/scitas_three_day --twelve-day-root outputs/scitas_results
```

## Limits

These are single-run results on the validation split used for checkpoint
selection. They do not measure performance on independent days or show that
the gains would hold for other three-day subsets. Labels are based on aircraft
proximity, a proxy for acoustic audibility. The elapsed times describe these
specific jobs; the runs used different numbers of epochs.
