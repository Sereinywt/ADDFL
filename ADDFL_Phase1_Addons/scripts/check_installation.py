#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quick import/version check for the Phase-1 server environment."""
import sys
from pathlib import Path
ADDON_DIR = Path(__file__).resolve().parents[1]
ROOT = ADDON_DIR.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ADDON_DIR))

try:
    import torch
    import torchvision
    import numpy
    import sklearn
    from PIL import Image  # noqa: F401
    from tqdm import tqdm  # noqa: F401
    import adversarial_phase1_rebuttal  # noqa: F401
except Exception as exc:
    print(f"[FAIL] Import check failed: {type(exc).__name__}: {exc}")
    raise

print("[PASS] ADDFL Phase-1 imports are available")
print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NumPy:", numpy.__version__)
print("scikit-learn:", sklearn.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA device:", torch.cuda.get_device_name(0))
