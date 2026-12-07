# SCITAS results: three vs. twelve training days

For both CNNs, training on twelve days improved validation loss, average
precision, and F1 at the selected checkpoint. The three-day jobs took about half
as long. CNN v2 had the higher F1 on three days; CNN v1 had the higher F1 on
twelve days.

The figures and tables in this report are aggregate results.

## Setup and verification

The [three-day profile](README.md#training) uses
2025-11-16, 2026-04-16, and 2026-10-16, a subset of the
[twelve-day profile](README.md#training). The metric histories account for
16,733 and 67,565 training windows, respectively. The profiles use the same
validation dates (2026-03-23 and 2026-09-21); all four histories report
11,489 validation windows, including 2,471 proxy positives (21.5%).

In each `metrics.json`, the recorded `best_epoch` matches the epoch with the
lowest validation loss. The table and figure use the validation metrics from
that epoch, not the peak F1 from the training run. All four runs stopped early,
three epochs after their selected epoch.

The archived jobs used NVIDIA L40S and a CUDA 12.6 PyTorch environment. For
the twelve-day jobs, the logs report PyTorch 2.8.0+cu126 and all seven logged
validation loss and F1 values match the histories to four decimal places.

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
uv run --locked python scripts/plot_scitas_cnn.py --three-day-root outputs/scitas_three_day --twelve-day-root outputs/scitas_results --output outputs/scitas-three-vs-twelve-days.png
```

The twelve-day learning curves also show why the selection criterion matters.
Peak validation F1 was 0.6094 at epoch 5 for v1 and 0.6041 at epoch 2 for v2;
both checkpoints were selected at epoch 4 by loss. At epoch 5, v2's AP reached
0.7144 while F1 dropped to 0.3383 and recall at 0.5 to 0.2064.

## Limits

These are single-run results on the validation split used for checkpoint
selection. They do not measure performance on independent days or show that
the gains would hold for other three-day subsets. Labels are based on aircraft
proximity, a proxy for acoustic audibility. The elapsed times describe these
specific jobs; the runs used different numbers of epochs.

## Error analysis at the selected checkpoints

**At least one CNN is wrong on 2,098 validation windows.** All four CNNs miss
1,150 of the 2,471 proxy-positive windows (46.5%) and falsely flag 276
proxy-negative windows. At a 0.5 threshold, combining the four models
with an “any positive” rule would still miss those windows. CNN v1 gains more
recall from twelve training days, but CNN v2 issues substantially fewer proxy
false alerts. The largest difference in error rates is between the two stations.

### Verification and scope

The two local validation Parquet files contain 5,746 and 5,743 rows (1,265 and
1,206 positives). We matched `reproduction.json` against each run's
minimum-validation-loss entry in `metrics.json`. Epochs and confusion matrices
match exactly, as do precision, recall, F1 and accuracy. The largest absolute
AP difference is 0.000003854 (v1, 3 days). The 0.5 threshold sweep and the sums
of the day, station and hour tables independently reconcile to the same counts.
We also matched every exported error row to its original Parquet row by
station, UTC start and end times, and proxy label. The four error flags agree
with the saved logits and the probabilities agree with their sigmoid values.
These figures use the archived error export. The 0.5 decision uses a nonnegative
logit, as in training, rather than a rounded display probability. A local CPU
replay returned one fewer FP for v1 / 12 days (597 vs. 598 in the GPU archive).
The smallest archived logit among those 598 false positives is about
`+2.56e-6`. A sign change that close to zero is consistent with numerical
differences between inference backends; the exact change would require comparing
the logits from both runs. The cutoff and predictions are left as computed, so
the replay can differ from the archived confusion matrix. See the
[CUDA checkpoint replay](README.md#evaluation)
for the commands to check the four GPU decision sets against the archive.

| Model | Epoch | TN | FP | FN | TP | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 / 3 days | 2 | 8,535 | 483 | 1,329 | 1,142 | 70.3% | 46.2% | 5.36% |
| v2 / 3 days | 6 | 8,691 | 327 | 1,373 | 1,098 | 77.1% | 44.4% | 3.63% |
| v1 / 12 days | 4 | 8,420 | 598 | 1,164 | 1,307 | 68.6% | 52.9% | 6.63% |
| v2 / 12 days | 4 | 8,694 | 324 | 1,336 | 1,135 | 77.8% | 45.9% | 3.59% |

Here FP means a predicted positive on a proxy negative, and FN a predicted
negative on a proxy positive. Aircraft proximity is not acoustic ground truth:
an FN is not necessarily a missed audible aircraft, and an FP is not necessarily
a spurious acoustic alert. These are two validation days also used to select
checkpoints, not an independent estimate of field performance. Adjacent windows
may be correlated; counts are windows, not unique flights or events.

### What all four models miss

| Number of models wrong | Proxy negatives (FP) | Proxy positives (FN) |
| ---: | ---: | ---: |
| 0 | 8,345 | 1,046 |
| 1 | 234 | 86 |
| 2 | 95 | 51 |
| 3 | 68 | 138 |
| 4 | 276 | 1,150 |

![Number of CNNs wrong per window for proxy negatives and positives](figures/scitas-shared-errors.png)

- **2,098 windows** have at least one error: 673 proxy negatives and 1,425 proxy
  positives. The four-way intersection is 1,426 windows. The 1,150 shared FNs
  account for 80.7% of all proxy positives missed by at least one model; the 276
  shared FPs are 3.1% of all proxy negatives.
- **Combining scores at the same operating point has limited headroom.** An
  “any positive” rule yields 53.5% recall with 673 FPs, versus v1 / 12 days at
  52.9% recall with 598 FPs: only 14 more proxy positives found for 75 more FPs.
  An “all positive” rule yields 42.3% recall with 276 FPs. This does not rule out
  other score-combination or thresholding strategies.
- **Shared misses are concentrated at station A.** The joined export shows
  939 shared FNs at station A and 211 at station B. By day, 518 fall in March
  and 632 in September. Station B accounts for 274 of the 276 shared FPs.

### What changes from three to twelve days

| Architecture | Error | Persisted | Corrected | Introduced | Correct both times | Net errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| v1 | FP | 411 | 72 | 187 | 8,348 | +115 |
| v1 | FN | 1,151 | 178 | 13 | 1,129 | −165 |
| v2 | FP | 291 | 36 | 33 | 8,658 | −3 |
| v2 | FN | 1,307 | 66 | 29 | 1,069 | −37 |

v1 corrected 178 misses and introduced 13, but also introduced 187 false
alerts while correcting 72. The result was 50 fewer total proxy errors. v2
corrected 66 misses and introduced 29, for 40 fewer total errors after also
counting its FP changes. Its near-constant FP total hides 69 windows changing
status. These are paired counts on the same windows; they do not isolate a
causal effect of training-set size.

### Which architecture suits which alert budget?

At 0.5, compared with v1, v2 produces **156 fewer FPs and 44 fewer TPs** on
three days, and **274 fewer FPs and 172 fewer TPs** on twelve days. FN overlap
(Jaccard, intersection/union) between architectures is 92.9% on three days and
86.3% on twelve days; FP overlap is only 63.0% and 51.6%. On twelve days, 284
FPs are unique to v1 but 10 are unique to v2: v2's alerts are not a strict subset.

The trade-off depends on the cutoff. In the sampled sweep, v2 / 12 days at 0.4
gets 51.6% recall with 606 FPs, near v1 / 12 days at 0.5 (52.9%, 598 FPs).
At an identical count of 209 FPs, v1 / 12 days at 0.7 finds 1,009 positives
and v2 / 12 days at 0.6 finds 998. Conversely, matching the 60% recall region
can cost roughly one thousand FPs (v1 / 12 days at 0.4: 59.9%, 977 FPs).
These examples do not select a deployment threshold. Compare models at a
common alert budget, then validate the choice on held-out days and reviewed
acoustic windows.

### Where the errors occur

Each cell shows **FPR / FNR** in percent, with support as **negatives / positives**.
Station names are pseudonyms, ordered by the station identifier in the aggregate.

| Stratum | Support | v1 / 3 days | v2 / 3 days | v1 / 12 days | v2 / 12 days |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2026-03-23 | 4,481 / 1,265 | 7.23 / 47.83 | 5.11 / 48.54 | 9.75 / 41.26 | 4.80 / 48.22 |
| 2026-09-21 | 4,537 / 1,206 | 3.50 / 60.03 | 2.16 / 62.94 | 3.55 / 53.23 | 2.40 / 60.20 |
| Station A | 4,712 / 1,018 | 0.13 / 96.86 | 0.11 / 96.95 | 0.45 / 92.24 | 0.04 / 99.31 |
| Station B | 4,306 / 1,453 | 11.08 / 23.61 | 7.48 / 26.57 | 13.40 / 15.49 | 7.48 / 22.37 |

All models have fewer false alerts per negative and more misses per positive
in September than in March. For v1, 113 of the net 115 extra FPs after moving
to twelve training days occur in March. Station A sees almost no positive
predictions; for v2 / 12 days it has 7 TPs and 2 FPs in 5,730 windows. Station B
accounts for 322 of that model's 324 FPs. This makes station and label audits
more useful first steps than optimizing an overall F1 alone.

In the pooled hourly table (Europe/Zurich), all four models have no FPs at
01:00–03:59, when there are 1,435 proxy negatives and no proxy positives.
No model's recall can be assessed there. v1 / 12 days has its highest pooled
hourly FPR at 11:00 (44/278, 15.8%); its largest FN *count* is at 12:00
(104/230, 45.2%), not its highest supported FNR, at 19:00 (85/155, 54.8%,
restricting to hours with at least 20 positives). Pooled hour-of-day effects
may reflect which station, date or traffic mix contributes to each hour.

### What the scores and spectrograms can establish

**Confirmed from the saved scores:** 970 of the 1,150 shared misses (84.3%)
still have all four positive-class scores below 0.4. Median scores within
that 1,150-window cohort are 0.201, 0.233, 0.259 and 0.215 (v1/3, v2/3,
v1/12, v2/12). These are scores from a cohort selected at 0.5, not a
calibration result or a recommendation to change the cutoff.

**Not established:** this analysis does not verify any recurring spectrogram
pattern or its frequency. Individual-window inspection requires the private
Parquets and error export; this report contains only aggregate figures.

**Hypotheses to test:** weak or masked aircraft signatures, a station-specific
recording or preprocessing difference, and proximity labels for events with
little audible energy could all contribute to the station-A pattern. Shared FPs
may include other broadband sources or audible aircraft absent from the proxy.
Inspect shared FNs, shared FPs and mixed errors across both days and stations
with a common intensity scale within each page. For a defensible follow-up,
sample before looking at the spectra, match proxy-label controls on station,
day and hour, and review the source independently of the CNN scores. Do not
infer source identity from spectrogram shape alone.

## Dataset audit

The historical audit checked 81,417 rows across the 15 candidate Parquets.
All files passed structural checks: dates matched file names and did not leak
between splits, station/start keys were unique, and spectra were finite with
shape `30 × 801`. Each audited local day has 2,880 expected slots per station.
The observed gaps are gaps in complete SONIC windows; the Parquets don't
identify the upstream cause. Station A retained about 82% on October 16, and
station B had a 30-minute morning gap on September 16.

| May candidate | Station A windows (positives) | Station B windows (positives) | Combined coverage |
| --- | ---: | ---: | ---: |
| 2026-05-16 | 2,363 (401) | 0 (0) | 41.02% |
| 2026-05-23 | 2,649 (356) | 2,879 (558) | 95.97% |

Replacing May 16 with May 23 restores the second station and adds 3,165
windows. This verifies better coverage, not better labels. On the 2,204
local slots retained on both days at station A, the positive rate was 14.02%
on May 23 and 17.56% on May 16. The audit could not distinguish real traffic
differences from missed observations. An unmatched window is labeled zero;
missing or unusable FLIGHTS observations can therefore look like the true
absence of a qualifying jet. Recovering feed availability and reviewing
acoustic ground truth remain follow-up work.

## Earlier single-day experiments

The first exploratory v1 run had a validation loss of 0.3581 at epoch 20 and
AP of 0.6081. F1 was 0.4664 at 0.5 (precision 0.7586, recall 0.3367) and
0.5233 at 0.3 (precision 0.6081, recall 0.4592).

A later matched comparison trained both models for 20 epochs on CPU on
2026-09-16, with 4,474 training and 1,119 validation windows (196 positives).
The first exploratory v1 run used a different shuffling setup.

| Model | Best epoch | Loss | AP | Precision at 0.5 | Recall at 0.5 | F1 at 0.5 | F1 at 0.3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | 18 | 0.3521 | 0.6034 | 0.7143 | 0.3316 | 0.4530 | 0.5296 |
| v2 | 16 | 0.3450 | 0.6088 | 0.7041 | 0.3520 | 0.4694 | 0.5230 |

The convolution diagnostics on these checkpoints found finite nonconstant
filters and finite, nonzero gradients in every convolution on a synthetic
batch. Nine v1 channels were silent after ReLU on the validation set and on
balanced samples from both SCITAS validation dates. No v2 channel was silent
on the single-day validation set. Positive activation rates per convolution
were 51.71%, 20.56% and 46.31% for v1, and 48.73% and 53.80% for v2.
These checks do not isolate the role of batch normalization from the changes
in depth and width, or establish that v2 generalizes better.
