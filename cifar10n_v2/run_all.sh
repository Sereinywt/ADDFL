#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${LABELS:?set official CIFAR-10_human.pt path}"
: "${OUT:?set new output path}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
python -u "$HERE/run.py" --labels "$LABELS" --out "$OUT" "$@"
