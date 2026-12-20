#!/usr/bin/env bash
set -euo pipefail
ADDON_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$ADDON_DIR")"
cd "$PROJECT_ROOT"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/dataset}"
SEED="${SEED:-42}"
BASE="$PROJECT_ROOT/phase1_outputs/CIFAR10/RandomDataNoise/ResNet18/seed_${SEED}"
POOL="$PROJECT_ROOT/phase1_outputs/diagnostic_pools/CIFAR10_seed_${SEED}"
RUN="$PROJECT_ROOT/phase1_outputs/diagnostic_runs/CIFAR10_seed_${SEED}"
SHARED_MODELS="$BASE/uniform_n1/model_cache"

python "$ADDON_DIR/scripts/build_diagnostic_pool.py" \
  --data_root "$DATA_ROOT" --dataset_name CIFAR10 \
  --noise_type RandomDataNoise --model_name ResNet18 \
  --model_args "$ADDON_DIR/configs/cifar10_model_args_phase1.pth" \
  --seed "$SEED" --n_per_class 20 --out_dir "$POOL"

python "$ADDON_DIR/adversarial_phase1_rebuttal.py" \
  --data_root "$DATA_ROOT" --dataset_name CIFAR10 \
  --noise_type RandomDataNoise --model_name ResNet18 \
  --model_args "$ADDON_DIR/configs/cifar10_model_args_phase1.pth" \
  --seed "$SEED" --image_size '(32, 32, 3)' \
  --feature_root "$POOL" --proxy_type uniform --proxy_per_class 1 \
  --output_dir "$RUN" --model_cache_dir "$SHARED_MODELS" \
  --reuse_model_cache

python "$ADDON_DIR/scripts/check_phase1_outputs.py" --run_dir "$RUN" --num_classes 10
python "$ADDON_DIR/scripts/evaluate_hard_vs_fault.py" \
  --run_dir "$RUN" --manifest "$POOL/manifest.json"
