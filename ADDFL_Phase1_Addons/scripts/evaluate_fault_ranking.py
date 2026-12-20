#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate a Phase-1 ranked list against name2isfault.json."""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ADDON_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ADDON_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
from utils.evaluation import APFD, POBL, RAUC


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def norm(s):
    base = os.path.basename(str(s).replace("\\", "/"))
    match = re.search(r"__([0-9]+\.png)$", base, flags=re.IGNORECASE)
    return match.group(1) if match else base


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--name2isfault", required=True)
    args = p.parse_args()
    run_dir = Path(args.run_dir)
    mapping_raw = load_json(args.name2isfault)
    mapping = {norm(k): int(v is True or str(v).lower() in ("1", "true")) for k, v in mapping_raw.items()}
    pairs = load_json(run_dir / "noManual_sorted_score_list.json")
    names, scores = [], []
    for path, score in pairs:
        names.append(norm(path))
        scores.append(float(score))
    labels = np.asarray([mapping.get(name, 0) for name in names], dtype=int)
    scores = np.asarray(scores, dtype=float)
    n = len(labels)
    m = int(labels.sum())
    if n == 0:
        raise RuntimeError("Ranking list is empty.")
    if m == 0:
        metrics = {"n": n, "faults": 0, "PoBL@10%": None, "RAUC": None, "APFD": None, "AUC-ROC": None}
    else:
        results = [norm(x) for x in names]
        mapping_norm = {norm(k): int(v) for k, v in mapping.items()}
        k = max(1, int(math.ceil(0.10 * n)))
        pobl = float(POBL(results, mapping_norm, 0.10))
        try:
            rauc = float(RAUC(results, mapping_norm))
        except Exception:
            rauc = None
        try:
            apfd = float(APFD(results, mapping_norm))
        except Exception:
            apfd = None
        auc = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None
        metrics = {
            "n": n, "faults": m, "PoBL@10%": pobl,
            "RAUC": rauc, "APFD": apfd, "AUC-ROC": auc
        }
    with open(run_dir / "fault_ranking_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
