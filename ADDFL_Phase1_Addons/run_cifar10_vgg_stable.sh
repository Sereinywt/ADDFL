#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/ywt/ADDFL_Phase1_Addons

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

DATA="/root/autodl-tmp/ywt/dataset"
PROJECT="/root/autodl-tmp/ywt"

MODEL_ARGS="$DATA/cifar10_model_args_no_norm.pth"
CLASS_PATH="$DATA/cifar10_classes.json"
CLEAN_CKPT="$DATA/OriginalTrainData/CIFAR10/VGG.pth"
TEST_ROOT="$DATA/OriginalTestData/CIFAR10/test"

NOISES=(
  "RandomLabelNoise"
  "SpecificLabelNoise"
  "RandomDataNoise"
  "SpecificDataNoise"
)

mkdir -p logs

for NOISE in "${NOISES[@]}"; do
    echo
    echo "=============================================================="
    echo "START CIFAR-10 VGG-16: $NOISE"
    echo "=============================================================="

    TRAIN_ROOT="$DATA/$NOISE/CIFAR10/train"
    OUT="$PROJECT/phase1_outputs_cifar10_vgg_stable/$NOISE/VGG/seed_42/uniform_n1"
    CACHE="$OUT/model_cache"

    mkdir -p "$OUT" "$CACHE"

    # Stage 1: train a stable adversarial model from the original clean checkpoint.
    python -u train_vgg16_adv_stable.py \
        --class_path "$CLASS_PATH" \
        --model_args "$MODEL_ARGS" \
        --model_clean_path "$CLEAN_CKPT" \
        --train_noisy_root "$TRAIN_ROOT" \
        --test_root "$TEST_ROOT" \
        --image_size "(32,32,3)" \
        --output_dir "$OUT" \
        --model_cache_dir "$CACHE" \
        --seed 42 \
        --device cuda:0 \
        --batch_size 128 \
        --num_workers 4 \
        --epochs 2 \
        --feature_lr 0.000005 \
        --classifier_lr 0.00001 \
        --weight_decay 0.00001 \
        --epsilon 0.01 \
        --alpha 0.002 \
        --attack_steps 3 \
        --kd_weight 2.0 \
        --temperature 2.0 \
        2>&1 | tee "$OUT/stable_training.log"

    # Stage 2: reuse the trained Adv checkpoint and run the standard ADDFL
    # feature extraction + proxy construction + ranking pipeline.
    python -u adversarial_phase1_rebuttal.py \
        --data_root "$DATA" \
        --dataset_name CIFAR10 \
        --noise_type "$NOISE" \
        --model_name VGG \
        --class_path "$CLASS_PATH" \
        --model_args "$MODEL_ARGS" \
        --model_clean_path "$CLEAN_CKPT" \
        --train_clean_root "$DATA/OriginalTrainData/CIFAR10/train" \
        --train_noisy_root "$TRAIN_ROOT" \
        --test_root "$TEST_ROOT" \
        --image_size "(32,32,3)" \
        --seed 42 \
        --device cuda:0 \
        --batch_size 128 \
        --num_workers 4 \
        --adv_epochs 1 \
        --adv_lr 0.00001 \
        --attack_steps 3 \
        --pgd_epsilon 0.01 \
        --pgd_alpha 0.002 \
        --proxy_type uniform \
        --proxy_per_class 1 \
        --output_dir "$OUT" \
        --model_cache_dir "$CACHE" \
        --reuse_model_cache \
        2>&1 | tee "$OUT/adfll_phase1.log"

    echo "[DONE] $NOISE -> $OUT"
done

python -u evaluate_cifar10_vgg_stable.py \
    --data_root "$DATA" \
    --output_root "$PROJECT/phase1_outputs_cifar10_vgg_stable"

echo
echo "ALL FOUR CIFAR-10 VGG-16 EXPERIMENTS COMPLETED."
