#!/usr/bin/env bash
# Foreground launcher for the 31 not-yet-verified synthetic ADDFL combinations.
# It prints progress in the terminal and also writes one log per run.
set -euo pipefail

cd /root/autodl-tmp/ywt/ADDFL_Phase1_Addons

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

DATA="/root/autodl-tmp/ywt/dataset"
PROJECT="/root/autodl-tmp/ywt"
ADDON="$PWD"
OUTROOT="$PROJECT/phase1_outputs_rebuttal_timed_adv10"
mkdir -p logs "$OUTROOT"

NOISES=(RandomLabelNoise SpecificLabelNoise RandomDataNoise SpecificDataNoise)

run_main() {
    local DS="$1" MODEL="$2" NOISE="$3" REUSE="${4:-no}"
    local OUT="$OUTROOT/$DS/$NOISE/$MODEL/seed_42/uniform_n1"
    mkdir -p "$OUT"

    echo
    echo "===================================================================="
    echo "START ADDFL | dataset=$DS | model=$MODEL | noise=$NOISE"
    echo "output=$OUT"
    echo "===================================================================="

    local EXTRA=()
    if [[ "$REUSE" == "yes" ]]; then
        EXTRA+=(--reuse_model_cache)
    fi

    python -u adversarial_phase1_rebuttal.py \
        --data_root "$DATA" \
        --dataset_name "$DS" \
        --noise_type "$NOISE" \
        --model_name "$MODEL" \
        --seed 42 \
        --device cuda:0 \
        --batch_size 128 \
        --num_workers 4 \
        --adv_epochs 10 \
        --adv_lr 0.001 \
        --attack_steps 7 \
        --pgd_epsilon 0.03 \
        --pgd_alpha 0.007 \
        --proxy_type uniform \
        --proxy_per_class 1 \
        --top_ranked_fraction 0.10 \
        --top_ranked_k 100 \
        --output_dir "$OUT" \
        --model_cache_dir "$OUT/model_cache" \
        "${EXTRA[@]}" \
        2>&1 | tee "logs/timed_${DS}_${MODEL}_${NOISE}.log"

    echo "[COMPLETED] $DS / $MODEL / $NOISE"
}

# 1) MNIST: LeNet-1 and LeNet-5 (8 runs)
for MODEL in LeNet1 LeNet5; do
    for NOISE in "${NOISES[@]}"; do
        run_main MNIST "$MODEL" "$NOISE"
    done
done

# 2) KMNIST: LeNet-5 RandomLabelNoise already has a normalized Phase-1 run.
# Skip that one; run its other three noises, plus all four ResNet-18 noises.
for NOISE in SpecificLabelNoise RandomDataNoise SpecificDataNoise; do
    run_main KMNIST LeNet5 "$NOISE"
done
for NOISE in "${NOISES[@]}"; do
    run_main KMNIST ResNet18 "$NOISE"
done

# 3) EMNIST: LeNet-5 and ResNet-18 (8 runs)
for MODEL in LeNet5 ResNet18; do
    for NOISE in "${NOISES[@]}"; do
        run_main EMNIST "$MODEL" "$NOISE"
    done
done

# 4) CIFAR-100 ResNet-18 (4 runs)
for NOISE in "${NOISES[@]}"; do
    run_main CIFAR100 ResNet18 "$NOISE"
done

# 5) CIFAR-100 VGG-16: use the same BN-stable VGG fine-tuning recipe that
# was successful for CIFAR-10 VGG, then run the complete ADDFL pipeline.
# The stable trainer is timed separately; the main runner reuses that checkpoint.
for NOISE in "${NOISES[@]}"; do
    OUT="$OUTROOT/CIFAR100/$NOISE/VGG/seed_42/uniform_n1"
    CACHE="$OUT/model_cache"
    mkdir -p "$OUT" "$CACHE"

    echo
    echo "===================================================================="
    echo "START CIFAR-100 VGG stable adversarial fine-tuning: $NOISE"
    echo "===================================================================="

    python -u train_vgg16_adv_stable_timed.py \
        --dataset_name CIFAR100 \
        --class_path "$DATA/cifar100_classes.json" \
        --model_args "$DATA/cifar100_model_args.pth" \
        --model_clean_path "$DATA/OriginalTrainData/CIFAR100/VGG.pth" \
        --train_noisy_root "$DATA/$NOISE/CIFAR100/train" \
        --test_root "$DATA/OriginalTestData/CIFAR100/test" \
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
        2>&1 | tee "logs/timed_CIFAR100_VGG_${NOISE}_stable_train.log"

    run_main CIFAR100 VGG "$NOISE" yes
 done

echo
echo "===================================================================="
echo "ALL 31 REMAINING SYNTHETIC ADDFL COMBINATIONS COMPLETED"
echo "Output root: $OUTROOT"
echo "===================================================================="
