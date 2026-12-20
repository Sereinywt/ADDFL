#!/usr/bin/env bash
set -euo pipefail
ADDON_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$ADDON_DIR")"
cd "$PROJECT_ROOT"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/dataset}"
SEED="${SEED:-42}"
python "$ADDON_DIR/scripts/run_proxy_ablation.py" \
  --data_root "$DATA_ROOT" --dataset_name CIFAR10 \
  --noise_type RandomDataNoise --model_name ResNet18 \
  --model_args "$ADDON_DIR/configs/cifar10_model_args_phase1.pth" \
  --image_size '(32, 32, 3)' --seed "$SEED" \
  --proxy_types uniform,gaussian,real_flip,proxy_free \
  --proxy_counts 1,5,10 \
  --output_root "$PROJECT_ROOT/phase1_outputs/proxy_ablation"
