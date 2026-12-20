#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/ywt/ADDFL_Phase1_Addons

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

EPOCHS="${1:-}"

if [[ "$EPOCHS" != "5" && "$EPOCHS" != "10" ]]; then
    echo "Usage: bash run_mnist_epoch_test.sh {5|10}"
    exit 1
fi

DATA="/root/autodl-tmp/ywt/dataset"
PROJECT="/root/autodl-tmp/ywt"

# 先固定 LeNet1，比较四种噪声
MODELS=(LeNet1)

NOISES=(
    RandomLabelNoise
    SpecificLabelNoise
    RandomDataNoise
    SpecificDataNoise
)

OUTROOT="$PROJECT/phase1_outputs_mnist_adv${EPOCHS}epoch"

mkdir -p "$PROJECT/logs" "$OUTROOT"

for MODEL in "${MODELS[@]}"; do
    for NOISE in "${NOISES[@]}"; do

        OUT="$OUTROOT/MNIST/$NOISE/$MODEL/seed_42/uniform_n1"

        mkdir -p "$OUT"

        echo
        echo "================================================================"
        echo "MNIST | $MODEL | $NOISE | ADV EPOCHS=$EPOCHS"
        echo "Output: $OUT"
        echo "================================================================"

        python -u adversarial_phase1_rebuttal.py \
            --data_root "$DATA" \
            --dataset_name MNIST \
            --noise_type "$NOISE" \
            --model_name "$MODEL" \
            --seed 42 \
            --device cuda:0 \
            --batch_size 128 \
            --num_workers 4 \
            --adv_epochs "$EPOCHS" \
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
            2>&1 | tee "$PROJECT/logs/mnist_${MODEL}_${NOISE}_adv${EPOCHS}epoch.log"

        echo "[COMPLETED] $MODEL / $NOISE / Epoch=$EPOCHS"

    done
done

echo
echo "================================================================"
echo "MNIST ADV EPOCH $EPOCHS EXPERIMENTS COMPLETED"
echo "Output: $OUTROOT"
echo "================================================================"
