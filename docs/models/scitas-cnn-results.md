# SCITAS GPU results: CNN v1 vs. v2

At the selected epoch, **v1 had lower validation loss and higher average
precision and F1**. At the 0.5 threshold, **v2 traded recall for higher
precision**. This comparison uses the same validation split as checkpoint
selection, so it does not establish which model generalizes better.

## Runs and verification

- Both full runs used multi-day training. The aggregate histories account for
  67,565 training windows and 11,489 validation windows in each run, consistent
  with the [12-day training and 2-day validation profile](README.md#training).
  Validation includes 2,471 proxy positives (21.5%).
- Both logs report CUDA on NVIDIA L40S with PyTorch 2.8.0+cu126 and CUDA 12.6.
  This differs from the PyTorch/CUDA stack described in the
  [runbook](README.md#scitas-gpu-runbook). The histories do not record resolved
  settings, so the full run configurations could not be independently matched.
- For both models, all seven logged validation loss and F1 values match the
  saved histories to four decimal places. Both logs report early stopping at
  epoch 7, after three epochs without a lower validation loss. Epoch 4 is the
  minimum-loss epoch for both models.

## Validation at the minimum-loss epoch

Precision, recall, F1 and accuracy use a probability threshold of 0.5. Average
precision (AP) summarizes ranking across thresholds; it is reported directly
from the histories.

| Model | Selected epoch | Loss ↓ | AP ↑ | Precision ↑ | Recall ↑ | F1 ↑ | Accuracy ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN v1 | 4 | **0.3538** | **0.7104** | 0.6861 | **0.5289** | **0.5973** | 0.8466 |
| CNN v2 | 4 | 0.3593 | 0.6923 | **0.7779** | 0.4593 | 0.5776 | **0.8555** |

At this operating point, v2 produced 274 fewer false positives (324 vs. 598)
and 172 more false negatives (1,336 vs. 1,164) than v1. The higher accuracy
for v2 therefore does not translate to better detection of the positive class.

## Learning curves

The hollow markers indicate the minimum-loss epoch. Peak validation F1 came
at epoch 5 for v1 (0.6094) and epoch 2 for v2 (0.6041); neither peak was used
for selection. At epoch 5, v2's F1 dropped to 0.3383 while AP rose to 0.7144.
Its recall at 0.5 fell to 0.2064, illustrating that the fixed-threshold score
and the ranking metric can move in different directions.

![Training and validation loss by epoch for CNN v1 and v2](figures/scitas-loss.png)

![Validation F1 at 0.5 and average precision by epoch for CNN v1 and v2](figures/scitas-validation-scores.png)

Regenerate both figures from the two full-run `metrics.json` files, using an
environment with Matplotlib installed:

```bash
python scripts/plot_scitas_cnn.py --root outputs/scitas_results --output-dir docs/models/figures
```

## Limits

The comparison uses aggregate training histories only. It includes no
independent test result, threshold sweep, or station/day breakdown. The labels
measure aircraft proximity as a proxy for acoustic audibility; missing aircraft
observations can affect the negatives. Before choosing an operating threshold
or claiming an architecture advantage, repeat the runs across seeds and evaluate
on independent days with per-day and per-station metrics.
