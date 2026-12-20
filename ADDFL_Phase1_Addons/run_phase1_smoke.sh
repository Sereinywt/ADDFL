#!/usr/bin/env bash
set -euo pipefail
ADDON_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$ADDON_DIR")"
cd "$PROJECT_ROOT"
python "$ADDON_DIR/scripts/check_installation.py"
python -m py_compile "$ADDON_DIR/adversarial_phase1_rebuttal.py" "$ADDON_DIR"/scripts/*.py
echo "[PASS] Phase-1 add-on syntax/import checks completed."
