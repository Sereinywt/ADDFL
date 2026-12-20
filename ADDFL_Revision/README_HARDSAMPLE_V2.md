# ADDFL Hard-Sample Diagnostic v2

This patch replaces only:

- `src/diagnostics.py`
- `scripts/run_hard_sample_diagnostic.py`

It does not modify the Clean/Adv checkpoints, the main ADDFL pipeline, the feature engine, or the original experiment outputs.

## Main changes

1. `--per-class 0` uses all clean-model misclassified samples from the held-out clean test set. For the current KMNIST ResNet18 run, this is expected to use the 116 previously counted errors, subject to the exact same checkpoint and preprocessing.
2. Each class contributes the same number of samples to all five groups. Clean-Easy and Clean-Hard are selected from clean-correct examples; Label-Fault and Input-Fault use additional, disjoint clean-correct source images.
3. Original source images are checked for overlap across all five groups.
4. Label-Fault uses seeded random incorrect labels instead of a fixed cyclic `c+1` mapping.
5. The report separates Label-Fault and Input-Fault comparisons and reports pairwise AUROC, Mann-Whitney p-values, Cliff's delta, and bootstrap 95% AUROC intervals for ADDFL scores.
6. Simple baselines are saved alongside ADDFL scores: Clean Loss, Adv Loss, absolute loss difference, probability discrepancy, model disagreement, Clean entropy, and Clean uncertainty.
7. Results are written to a new `fullpool_v2` subdirectory so the previous 20-per-group diagnostic is preserved.

## Install on the server

From the existing project directory:

```bash
cd /root/autodl-tmp/ywt/ADDFL_Revision
unzip -o ADDFL_HardSample_Diagnostic_v2.zip -d .
python -m py_compile src/diagnostics.py scripts/run_hard_sample_diagnostic.py
```

## Run in the foreground

```bash
python -u scripts/run_hard_sample_diagnostic.py \
  --config config/revision_config_kmnist_resnet18_retrained.json \
  --dataset KMNIST \
  --model ResNet18 \
  --noise RandomLabelNoise \
  --seed 42 \
  --distribution uniform \
  --k 5 \
  --per-class 0 \
  --input-noise-std 0.18 \
  --feature-mode full \
  --bootstrap 1000 \
  --tag fullpool_v2 \
  2>&1 | tee logs/04_hard_sample_fullpool_v2.log
```

`--per-class 0` is the formal full-pool setting. A positive value (for example `2`) is only a small smoke-test setting.

## Output

```text
outputs/diagnostics/KMNIST/ResNet18/RandomLabelNoise/seed_42/fullpool_v2/
  diagnostic_summary.json
  diagnostic_scores.json
  diagnostic_scores.csv
  metadata.json
```

## Interpretation cautions

- The five groups are a controlled diagnostic constructed from held-out clean test images. They are not a replacement for the main training-set fault-localization evaluation.
- Label-Fault and Input-Fault are reported separately; do not rely only on their pooled score.
- The baseline comparisons are important. If Clean Loss performs as well as ADDFL for Label-Fault, the paper must not claim that the discrepancy mechanism alone explains that result.
- The diagnostic sample is matched by class and uses disjoint source images, but it is still one dataset/model/noise setting. Repeat with additional seeds or independent settings before making broad generalization claims.
