#!/usr/bin/env bash
set -euo pipefail
ADDON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$ADDON_DIR")"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/dataset}"
SEED="${SEED:-42}"
N_PER_CLASS="${N_PER_CLASS:-20}"
NUM_WORKERS="${NUM_WORKERS:-4}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NORMALIZED_ARGS="$ADDON_DIR/configs/kmnist_model_args_phase1_normalized.pth"
BASE="$PROJECT_ROOT/phase1_outputs_normfix/KMNIST/RandomLabelNoise/LeNet5/seed_${SEED}/uniform_n1"
SHARED_MODELS="$BASE/model_cache"
POOL="$PROJECT_ROOT/phase1_outputs_normfix/diagnostic_pools/KMNIST_seed_${SEED}"
RUN="$PROJECT_ROOT/phase1_outputs_normfix/diagnostic_runs/KMNIST_seed_${SEED}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONPATH="$ADDON_DIR${PYTHONPATH:+:$PYTHONPATH}"

for p in "$NORMALIZED_ARGS" "$SHARED_MODELS/model_adv.pth" \
         "$DATA_ROOT/OriginalTrainData/KMNIST/LeNet5.pth"; do
  [[ -f "$p" ]] || { echo "[ERROR] Missing required file: $p" >&2; exit 2; }
done

python "$ADDON_DIR/scripts/build_diagnostic_pool.py" \
  --data_root "$DATA_ROOT" \
  --dataset_name KMNIST \
  --noise_type RandomLabelNoise \
  --model_name LeNet5 \
  --model_args "$NORMALIZED_ARGS" \
  --seed "$SEED" \
  --n_per_class "$N_PER_CLASS" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --device cuda:0 \
  --out_dir "$POOL"

python "$ADDON_DIR/adversarial_phase1_rebuttal.py" \
  --data_root "$DATA_ROOT" \
  --dataset_name KMNIST \
  --noise_type RandomLabelNoise \
  --model_name LeNet5 \
  --model_args "$NORMALIZED_ARGS" \
  --seed "$SEED" \
  --image_size '(28, 28, 1)' \
  --feature_root "$POOL" \
  --proxy_type uniform \
  --proxy_per_class 1 \
  --output_dir "$RUN" \
  --model_cache_dir "$SHARED_MODELS" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --device cuda:0 \
  --reuse_model_cache

python "$ADDON_DIR/scripts/check_phase1_outputs.py" \
  --run_dir "$RUN" --num_classes 10

python "$ADDON_DIR/scripts/evaluate_hard_vs_fault.py" \
  --run_dir "$RUN" --manifest "$POOL/manifest.json"

echo "[DONE] Normalized hard-vs-fault diagnostic: $RUN"
