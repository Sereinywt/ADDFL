#!/usr/bin/env bash
# ADDFL rebuttal experiments: remaining 32 synthetic settings.
# Fixed configuration: 10 epochs, full 41-D features, uniform proxy, K=1, seed=42.
# Foreground + sequential execution; one log per experiment.
set -Eeuo pipefail

cd /root/autodl-tmp/ywt/ADDFL_Phase1_Addons

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

DATA="/root/autodl-tmp/ywt/dataset"
PROJECT="/root/autodl-tmp/ywt"
OUTROOT="$PROJECT/phase1_outputs_rebuttal_timed_adv10"
LOGDIR="$PWD/logs_adv10"
mkdir -p "$OUTROOT" "$LOGDIR"

NOISES=(RandomLabelNoise SpecificLabelNoise RandomDataNoise SpecificDataNoise)

# Return success only when a completed run has the requested fixed configuration.
run_is_complete() {
    local out="$1"
    python - "$out" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
required = [
    p / "evaluation_metrics.json",
    p / "phase1_time.json",
    p / "run_config.json",
    p / "noManual_sorted_score_list.json",
    p / "top_ranked_summary.json",
    p / "top_ranked_samples_top10pct.json",
    p / "top_ranked_samples_top100.json",
]
if not all(x.is_file() and x.stat().st_size > 0 for x in required):
    raise SystemExit(1)
try:
    cfg = json.loads((p / "run_config.json").read_text())
    timing = json.loads((p / "phase1_time.json").read_text())
    required_timing_keys = {
        "stage_1_adversarial_model_generation_s",
        "stage_2_feature_extraction_s",
        "stage_3_detector_training_s",
        "stage_4_suspiciousness_ranking_s",
        "total_s",
    }
    ok = (
        required_timing_keys.issubset(timing.keys())
        and all(float(timing[k]) >= 0 for k in required_timing_keys)
        and float(timing.get("total_s", 0)) > 0
        and int(cfg.get("adv_epochs", -1)) == 10
        and cfg.get("proxy_type") == "uniform"
        and int(cfg.get("proxy_per_class", -1)) == 1
        and int(cfg.get("seed", -1)) == 42
        and timing.get("proxy_type") == "uniform"
        and int(timing.get("proxy_per_class", -1)) == 1
        and json.loads((p / "evaluation_metrics.json").read_text()).get("status") == "ok"
    )
except Exception:
    ok = False
raise SystemExit(0 if ok else 1)
PY
}

run_main() {
    local DS="$1" MODEL="$2" NOISE="$3" REUSE="${4:-no}" FORCE="${5:-no}"
    local OUT="$OUTROOT/$DS/$NOISE/$MODEL/seed_42/uniform_n1"
    local LOG="$LOGDIR/${DS}_${MODEL}_${NOISE}.log"
    mkdir -p "$OUT"

    if [[ "$FORCE" != "yes" ]] && run_is_complete "$OUT"; then
        echo "[SKIP] already completed with adv_epochs=10, uniform K=1, seed=42: $DS / $MODEL / $NOISE"
        return 0
    fi

    local EXTRA=()
    if [[ "$REUSE" == "yes" ]]; then
        EXTRA+=(--reuse_model_cache)
    fi

    echo
    echo "===================================================================="
    echo "START ADDFL | dataset=$DS | model=$MODEL | noise=$NOISE"
    echo "adv_epochs=10 | feature=full(41-D) | proxy=uniform | K=1 | seed=42"
    echo "output=$OUT"
    echo "log=$LOG"
    echo "===================================================================="

    python -u adversarial_phase1_rebuttal_optimized.py \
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
        --output_dir "$OUT" \
        --model_cache_dir "$OUT/model_cache" \
        "${EXTRA[@]}" \
        2>&1 | tee "$LOG"

    run_is_complete "$OUT" || {
        echo "[ERROR] Run ended without a valid completion record: $OUT" >&2
        return 1
    }
    echo "[COMPLETED] $DS / $MODEL / $NOISE"
}

# 1) MNIST: LeNet1 + LeNet5, all four fault types (8 runs).
for MODEL in LeNet1 LeNet5; do
    for NOISE in "${NOISES[@]}"; do
        run_main MNIST "$MODEL" "$NOISE"
    done
done

# 2) KMNIST: LeNet5 RandomLabelNoise was previously run with 1 epoch, so rerun it
# under the standardized 10-epoch configuration. ResNet18 RandomLabelNoise is
# already completed with 10 epochs; run its other three fault types (7 runs total).
for NOISE in "${NOISES[@]}"; do
    run_main KMNIST LeNet5 "$NOISE"
done
for NOISE in "${NOISES[@]}"; do
    run_main KMNIST ResNet18 "$NOISE"
done

# 3) EMNIST: LeNet5 + ResNet18, all four fault types (8 runs).
for MODEL in LeNet5 ResNet18; do
    for NOISE in "${NOISES[@]}"; do
        run_main EMNIST "$MODEL" "$NOISE"
    done
done

# 4) CIFAR-100: ResNet18, all four fault types (4 runs).
for NOISE in "${NOISES[@]}"; do
    run_main CIFAR100 ResNet18 "$NOISE"
done

# 5) CIFAR-100: VGG uses the BN-stable adversarial fine-tuner.
# It saves model_cache/model_adv.pth, which the standard ADDFL pipeline reuses.
# Set its fine-tuning length to 10 epochs to match the rebuttal configuration.
for NOISE in "${NOISES[@]}"; do
    OUT="$OUTROOT/CIFAR100/$NOISE/VGG/seed_42/uniform_n1"
    CACHE="$OUT/model_cache"
    SUMMARY="$OUT/stable_training_summary.json"
    mkdir -p "$OUT" "$CACHE"

    STABLE_OK=0
    if [[ -s "$SUMMARY" && -s "$CACHE/model_adv.pth" ]]; then
        STABLE_OK=$(python - "$SUMMARY" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print(1 if int(d.get("epochs", -1)) == 10 else 0)
except Exception:
    print(0)
PY
)
    fi

    if [[ "$STABLE_OK" != "1" ]]; then
        echo
        echo "===================================================================="
        echo "START CIFAR100 VGG stable adversarial fine-tuning: $NOISE"
        echo "epochs=10 | seed=42 | output=$OUT"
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
            --epochs 10 \
            --feature_lr 0.000005 \
            --classifier_lr 0.00001 \
            --weight_decay 0.00001 \
            --epsilon 0.01 \
            --alpha 0.002 \
            --attack_steps 3 \
            --kd_weight 2.0 \
            --temperature 2.0 \
            2>&1 | tee "$LOGDIR/CIFAR100_VGG_${NOISE}_stable_train.log"
    else
        echo "[SKIP STABLE TRAIN] 10-epoch stable VGG checkpoint exists: $NOISE"
    fi

    # Force the feature extraction/ranking stage to use the just-validated VGG cache.
    run_main CIFAR100 VGG "$NOISE" yes yes
done

echo
echo "===================================================================="
echo "ALL REMAINING 32 ADDFL SETTINGS COMPLETED"
echo "Output root: $OUTROOT"
echo "Log directory: $LOGDIR"
echo "===================================================================="
