#!/usr/bin/env bash
set -euo pipefail
ADDON_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$ADDON_DIR")"
cd "$PROJECT_ROOT"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/dataset}"
SEED="${SEED:-42}"
OUT="$PROJECT_ROOT/phase1_outputs/KMNIST/RandomLabelNoise/LeNet5/seed_${SEED}/uniform_n1"

python "$ADDON_DIR/adversarial_phase1_rebuttal.py" \
  --data_root "$DATA_ROOT" --dataset_name KMNIST \
  --noise_type RandomLabelNoise --model_name LeNet5 \
  --seed "$SEED" --image_size '(28, 28, 1)' \
  --proxy_type uniform --proxy_per_class 1 \
  --output_dir "$OUT" --model_cache_dir "$OUT/model_cache"

python "$ADDON_DIR/scripts/check_phase1_outputs.py" --run_dir "$OUT" --num_classes 10
python "$ADDON_DIR/scripts/evaluate_fault_ranking.py" \
  --run_dir "$OUT" \
  --name2isfault "$DATA_ROOT/RandomLabelNoise/KMNIST/train/name2isfault.json"
