#!/usr/bin/env bash
set -euo pipefail

ADDON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$ADDON_DIR")"

DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/dataset}"
SEED="${SEED:-42}"
ADV_EPOCHS="${ADV_EPOCHS:-1}"
ATTACK_STEPS="${ATTACK_STEPS:-7}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"

SOURCE_ARGS="${MODEL_ARGS_SOURCE:-$DATA_ROOT/kmnist_model_args.pth}"
NORMALIZED_ARGS="$ADDON_DIR/configs/kmnist_model_args_phase1_normalized.pth"

# Keep all corrected results and caches separate from the previous run.
OUT="$PROJECT_ROOT/phase1_outputs_normfix/KMNIST/RandomLabelNoise/LeNet5/seed_${SEED}/uniform_n1"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
# Ensure scripts launched from scripts/ can import modules in the add-on root.
export PYTHONPATH="$ADDON_DIR${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -f "$DATA_ROOT/kmnist_classes.json" ]]; then
  echo "[ERROR] Missing class mapping: $DATA_ROOT/kmnist_classes.json" >&2
  exit 2
fi
if [[ ! -f "$SOURCE_ARGS" ]]; then
  echo "[ERROR] Missing model args: $SOURCE_ARGS" >&2
  exit 2
fi
if [[ ! -f "$DATA_ROOT/OriginalTrainData/KMNIST/LeNet5.pth" ]]; then
  echo "[ERROR] Missing Clean checkpoint: $DATA_ROOT/OriginalTrainData/KMNIST/LeNet5.pth" >&2
  exit 2
fi
if [[ ! -f "$DATA_ROOT/RandomLabelNoise/KMNIST/train/name2isfault.json" ]]; then
  echo "[ERROR] Missing fault labels: $DATA_ROOT/RandomLabelNoise/KMNIST/train/name2isfault.json" >&2
  exit 2
fi

python "$ADDON_DIR/scripts/create_kmnist_normalized_args.py" \
  --source "$SOURCE_ARGS" \
  --output "$NORMALIZED_ARGS"

mkdir -p "$OUT"

echo "[CONFIG] DATA_ROOT=$DATA_ROOT"
echo "[CONFIG] SEED=$SEED"
echo "[CONFIG] ADV_EPOCHS=$ADV_EPOCHS"
echo "[CONFIG] OUT=$OUT"
echo "[CONFIG] normalized model args=$NORMALIZED_ARGS"

python "$ADDON_DIR/adversarial_phase1_rebuttal.py" \
  --data_root "$DATA_ROOT" \
  --dataset_name KMNIST \
  --noise_type RandomLabelNoise \
  --model_name LeNet5 \
  --model_args "$NORMALIZED_ARGS" \
  --seed "$SEED" \
  --image_size '(28, 28, 1)' \
  --proxy_type uniform \
  --proxy_per_class 1 \
  --adv_epochs "$ADV_EPOCHS" \
  --attack_steps "$ATTACK_STEPS" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --output_dir "$OUT" \
  --model_cache_dir "$OUT/model_cache"

python "$ADDON_DIR/scripts/evaluate_kmnist_models_normalized.py" \
  --data_root "$DATA_ROOT" \
  --normalized_model_args "$NORMALIZED_ARGS" \
  --run_dir "$OUT" \
  --batch_size 256 \
  --num_workers "$NUM_WORKERS"

python "$ADDON_DIR/scripts/check_phase1_outputs.py" \
  --run_dir "$OUT" --num_classes 10

python "$ADDON_DIR/scripts/evaluate_fault_ranking.py" \
  --run_dir "$OUT" \
  --name2isfault "$DATA_ROOT/RandomLabelNoise/KMNIST/train/name2isfault.json"

echo "[DONE] Normalization-fixed KMNIST Phase-1 run: $OUT"
