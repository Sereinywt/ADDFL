#!/usr/bin/env bash
set -euo pipefail
ADDON_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$ADDON_DIR")"
cd "$PROJECT_ROOT"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/dataset}"
SEED="${SEED:-42}"
python "$ADDON_DIR/scripts/run_proxy_ablation.py" \
  --data_root "$DATA_ROOT" --dataset_name KMNIST \
  --noise_type RandomLabelNoise --model_name LeNet5 \
  --seed "$SEED" --proxy_types uniform,gaussian,real_flip,proxy_free \
  --proxy_counts 1,5,10 \
  --output_root "$PROJECT_ROOT/phase1_outputs/proxy_ablation"
