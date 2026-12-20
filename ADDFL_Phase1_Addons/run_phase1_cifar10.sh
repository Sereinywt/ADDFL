#!/usr/bin/env bash
set -euo pipefail
ADDON_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$ADDON_DIR")"
cd "$PROJECT_ROOT"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/dataset}"
SEED="${SEED:-42}"
OUT="$PROJECT_ROOT/phase1_outputs/CIFAR10/RandomDataNoise/ResNet18/seed_${SEED}/uniform_n1"

python "$ADDON_DIR/adversarial_phase1_rebuttal.py" \
  --data_root "$DATA_ROOT" --dataset_name CIFAR10 \
  --noise_type RandomDataNoise --model_name ResNet18 \
  --model_args "$ADDON_DIR/configs/cifar10_model_args_phase1.pth" \
  --seed "$SEED" --image_size '(32, 32, 3)' \
  --proxy_type uniform --proxy_per_class 1 \
  --output_dir "$OUT" --model_cache_dir "$OUT/model_cache"

python "$ADDON_DIR/scripts/check_phase1_outputs.py" --run_dir "$OUT" --num_classes 10
python "$ADDON_DIR/scripts/evaluate_fault_ranking.py" \
  --run_dir "$OUT" \
  --name2isfault "$DATA_ROOT/RandomDataNoise/CIFAR10/train/name2isfault.json"
