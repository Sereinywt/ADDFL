# ADDFL Phase-1: next experiments after KMNIST normalization fix

This patch contains only new scripts. It does not include or replace the original ADDFL files, the existing Phase-1 main program, datasets, model weights, or previous outputs.

## 1. Audit the current near-perfect ranking result first

From `ADDFL_Phase1_Addons`:

```bash
python scripts/audit_phase1_ranking.py \
  --run_dir /root/autodl-tmp/ywt/phase1_outputs_normfix/KMNIST/RandomLabelNoise/LeNet5/seed_42/uniform_n1 \
  --name2isfault /root/autodl-tmp/ywt/dataset/RandomLabelNoise/KMNIST/train/name2isfault.json \
  --num_classes 10
```

This checks filename mapping coverage/collisions, duplicate normalized names, sorted-score integrity, top-10% recall/precision, recomputed AUC, and simple single-feature AUC baselines.

Do not report AUC=0.999 as a final result until mapping coverage is 100%, collisions and duplicates are zero, and the independent clean-hard diagnostic is complete.

## 2. Clean-hard vs injected-fault diagnostic

Run:

```bash
DATA_ROOT=/root/autodl-tmp/ywt/dataset \
SEED=42 \
bash run_phase1_diagnostic_kmnist_normfix.sh
```

This version explicitly uses the normalized model_args and reuses the already validated Adv checkpoint from:

`../phase1_outputs_normfix/KMNIST/RandomLabelNoise/LeNet5/seed_42/uniform_n1/model_cache/`

It does not retrain Adv. It builds a separate pool from the clean test set, then evaluates Clean-Easy, Clean-Hard, Clean-Misclassified, Label-Fault and Input-Fault groups.

## 3. Proxy-data ablation

Run only after the audit passes:

```bash
python scripts/run_proxy_ablation_normfix.py \
  --data_root /root/autodl-tmp/ywt/dataset \
  --normalized_model_args configs/kmnist_model_args_phase1_normalized.pth \
  --model_cache_dir /root/autodl-tmp/ywt/phase1_outputs_normfix/KMNIST/RandomLabelNoise/LeNet5/seed_42/uniform_n1/model_cache \
  --output_root /root/autodl-tmp/ywt/phase1_outputs_normfix/proxy_ablation \
  --seed 42 --device cuda:0 --batch_size 128 --num_workers 4
```

Default variants:
- Uniform: 1, 5, 10 proxy samples per class
- Gaussian: 1, 5, 10 proxy samples per class
- Real-Flip: 1, 5, 10 proxy samples per class
- Proxy-Free: Isolation Forest reference-only baseline

All variants reuse the same normalized Clean/Adv checkpoints. The summary is saved as `proxy_ablation_summary.csv`.

## Important
The current `ADV_EPOCHS=1` run is a pipeline validation run. First audit it and finish the controlled clean-hard diagnostic. Do not tune the Adv epochs merely to increase disagreement or AUC. Final reporting should use the prespecified protocol and multiple seeds after the experimental design is frozen.
