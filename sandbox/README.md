# Sandbox

Use this directory for exploratory notebooks and analyses. Reusable logic
discovered during exploration should be moved into `src/acras/` and covered by
tests before being used by pipeline scripts.
# VLF prediction comparisons

`06_vlf_validation_comparison.ipynb` compares the six VLF runs from array
5339085 with their matching LF/angular models from array 5331337, using saved
validation predictions. It shows positive windows detected only by VLF, only
by the model without VLF, or missed by both, with LF/VLF spectra and LF angular
profiles. Thresholds can be fixed at 0.5, chosen for validation F1, or selected
for recall >= 90%. Example selection uses a fixed seed. These are validation
examples and not test-set performance estimates.

Test evaluation is separate: `scripts/evaluate_vlf_kuma.sbatch` evaluates all
nine checkpoints on January 18 and September 21, with thresholds selected only
from validation predictions. Outputs contain aggregate metrics at the selected
threshold and 0.5, AUROC, average precision, and per-window test scores.
