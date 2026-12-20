#!/usr/bin/env bash
set -euo pipefail

# Override these variables if your project is stored elsewhere:
PROJECT="${PROJECT:-/root/autodl-tmp/ywt}"
ADDON="${ADDON:-$PROJECT/ADDFL_Phase1_Addons}"
DATA="${DATA:-$PROJECT/dataset}"
OUTROOT="${OUTROOT:-$PROJECT/phase1_outputs_stable_recipe_4}"
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda:0}"

cd "$ADDON"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

mkdir -p "$OUTROOT" logs

check_one() {
    local DS="$1"
    local NOISE="$2"
    local MODEL="$3"
    local DS_LOWER
    DS_LOWER="$(printf '%s' "$DS" | tr '[:upper:]' '[:lower:]')"

    local CLASS_FILE="$DATA/${DS_LOWER}_classes.json"
    local ARGS_FILE="$DATA/${DS_LOWER}_model_args.pth"
    local CKPT_A="$DATA/OriginalTrainData/$DS/$MODEL.pth"
    local CKPT_B="$DATA/OriginalTrainData/$DS/model_clean.pth"
    local TRAIN_DIR="$DATA/$NOISE/$DS/train"
    local TEST_DIR="$DATA/OriginalTestData/$DS/test"
    local FAULT_FILE="$TRAIN_DIR/name2isfault.json"

    [[ -f "$CLASS_FILE" ]] || { echo "[MISSING] $CLASS_FILE"; return 1; }
    [[ -f "$ARGS_FILE" ]] || { echo "[MISSING] $ARGS_FILE"; return 1; }
    [[ -f "$CKPT_A" || -f "$CKPT_B" ]] || {
        echo "[MISSING] clean checkpoint: $CKPT_A (or $CKPT_B)"
        return 1
    }
    [[ -d "$TRAIN_DIR" ]] || { echo "[MISSING] $TRAIN_DIR"; return 1; }
    [[ -d "$TEST_DIR" ]] || { echo "[MISSING] $TEST_DIR"; return 1; }
    [[ -f "$FAULT_FILE" ]] || { echo "[MISSING] $FAULT_FILE"; return 1; }

    echo "[CHECK OK] $DS | $NOISE | $MODEL"
}

echo "[PREFLIGHT] Checking all four combinations before starting..."
check_one EMNIST SpecificDataNoise LeNet5
check_one EMNIST SpecificLabelNoise ResNet18
check_one KMNIST RandomDataNoise LeNet5
check_one KMNIST RandomLabelNoise LeNet5
echo "[PREFLIGHT] All required paths exist."

run_one() {
    local ROW="$1"
    local DS="$2"
    local NOISE="$3"
    local MODEL="$4"
    local IMAGE_SIZE="$5"

    local OUT="$OUTROOT/row_${ROW}/${DS}/${NOISE}/${MODEL}/seed_42/uniform_n1"
    mkdir -p "$OUT"

    echo
    echo "================================================================================"
    echo "START ROW $ROW | $DS | $NOISE | $MODEL"
    echo "Output: $OUT"
    echo "================================================================================"

    "$PYTHON" -u train_stable_adv_generic.py \
        --data_root "$DATA" \
        --dataset_name "$DS" \
        --noise_type "$NOISE" \
        --model_name "$MODEL" \
        --image_size "$IMAGE_SIZE" \
        --output_dir "$OUT" \
        --seed 42 \
        --device "$DEVICE" \
        --batch_size 128 \
        --num_workers 4 \
        --stable_epochs 2 \
        --feature_lr 0.000005 \
        --classifier_lr 0.00001 \
        --weight_decay 0.00001 \
        --epsilon 0.01 \
        --alpha 0.002 \
        --stable_attack_steps 3 \
        --kd_weight 2.0 \
        --temperature 2.0 \
        --grad_clip 1.0 \
        --proxy_type uniform \
        --proxy_per_class 1 \
        2>&1 | tee "$OUT/run.log"

    echo "[COMPLETED] ROW $ROW | $DS | $NOISE | $MODEL"
}

# Screenshot red-box rows:
# 13: EMNIST / SpecificDataNoise / LeNet5
# 16: EMNIST / SpecificLabelNoise / ResNet18
# 17: KMNIST / RandomDataNoise / LeNet5
# 19: KMNIST / RandomLabelNoise / LeNet5

run_one 13 EMNIST SpecificDataNoise LeNet5 "(28, 28, 1)"
run_one 16 EMNIST SpecificLabelNoise ResNet18 "(32, 32, 1)"
run_one 17 KMNIST RandomDataNoise LeNet5 "(28, 28, 1)"
run_one 19 KMNIST RandomLabelNoise LeNet5 "(28, 28, 1)"

echo
echo "================================================================================"
echo "ALL FOUR STABLE-RECIPE RUNS COMPLETED"
echo "Consolidated results:"
echo "================================================================================"

"$PYTHON" - "$OUTROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = [
    (13, "EMNIST", "SpecificDataNoise", "LeNet5"),
    (16, "EMNIST", "SpecificLabelNoise", "ResNet18"),
    (17, "KMNIST", "RandomDataNoise", "LeNet5"),
    (19, "KMNIST", "RandomLabelNoise", "LeNet5"),
]

header = (
    f"{'Row':<5} {'Dataset':<9} {'Noise':<20} {'Model':<9} "
    f"{'CleanAcc':>9} {'AdvAcc':>9} {'APFD':>9} {'POBL10':>9} "
    f"{'RAUC':>9} {'ROC-AUC':>9}"
)
print(header)
print("-" * len(header))

for row, ds, noise, model in rows:
    out = root / f"row_{row}" / ds / noise / model / "seed_42" / "uniform_n1"
    stable_file = out / "stable_training_summary.json"
    metric_file = out / "detection_metrics.json"

    if not stable_file.exists():
        print(f"{row:<5} {ds:<9} {noise:<20} {model:<9} NOT FINISHED")
        continue

    stable = json.loads(stable_file.read_text(encoding="utf-8"))
    metrics = json.loads(metric_file.read_text(encoding="utf-8")) if metric_file.exists() else {}

    clean_acc = stable.get("clean_test", {}).get("accuracy", float("nan"))
    adv_acc = stable.get("adv_test", {}).get("accuracy", float("nan"))
    apfd = metrics.get("APFD", float("nan"))
    pobl10 = metrics.get("POBL@10%", float("nan"))
    rauc = metrics.get("RAUC", float("nan"))
    roc = metrics.get("ROC_AUC", float("nan"))

    print(
        f"{row:<5} {ds:<9} {noise:<20} {model:<9} "
        f"{clean_acc:>8.2f}% {adv_acc:>8.2f}% "
        f"{apfd:>9.4f} {pobl10:>9.4f} {rauc:>9.4f} {roc:>9.4f}"
    )

print(f"\nResult root: {root}")
PY

echo "================================================================================"
