#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate PoBL@10%, RAUC, and AUC-ROC for the four stable VGG runs."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


NOISES = [
    "RandomLabelNoise",
    "SpecificLabelNoise",
    "RandomDataNoise",
    "SpecificDataNoise",
]


def evaluate_one(root, gt_file):
    ranking_file = root / "noManual_sorted_score_list.json"
    if not ranking_file.is_file():
        raise FileNotFoundError(ranking_file)
    if not gt_file.is_file():
        raise FileNotFoundError(gt_file)

    with open(ranking_file, "r", encoding="utf-8") as f:
        ranking = json.load(f)
    with open(gt_file, "r", encoding="utf-8") as f:
        raw_gt = json.load(f)

    paths = [str(item[0]).replace("\\", "/") for item in ranking]
    scores = np.asarray([float(item[1]) for item in ranking], dtype=np.float64)
    names = [Path(p).name for p in paths]
    gt_names = [Path(str(k).replace("\\", "/")).name for k in raw_gt]

    if len(paths) != len(set(paths)):
        raise RuntimeError(f"Duplicate ranked paths in {root}")
    if len(names) != len(set(names)):
        raise RuntimeError(f"Duplicate ranked filenames in {root}")
    if len(gt_names) != len(set(gt_names)):
        raise RuntimeError(f"Duplicate GT filenames in {gt_file}")

    gt_map = {
        Path(str(k).replace("\\", "/")).name: int(v)
        for k, v in raw_gt.items()
    }
    missing = [name for name in names if name not in gt_map]
    if missing:
        raise RuntimeError(
            f"{len(missing)} ranked samples missing GT; examples={missing[:5]}"
        )

    y = np.asarray([gt_map[name] for name in names], dtype=np.int64)
    n = len(y)
    m = int(y.sum())

    if n == 0 or m == 0:
        raise RuntimeError(f"Empty ranking or no faults in {root}")

    k10 = int(0.10 * n)
    pobl10 = float(y[:k10].sum() / m)

    ideal = np.sort(y)[::-1]
    x = np.arange(101)
    curve = []
    ideal_curve = []

    for percentage in x:
        k = int(n * percentage / 100)
        curve.append(float(y[:k].sum() / m * 100))
        ideal_curve.append(float(ideal[:k].sum() / m * 100))

    denominator = float(np.trapz(ideal_curve, x))
    rauc = float(np.trapz(curve, x) / denominator) if denominator > 0 else float("nan")
    auc = float(roc_auc_score(y, scores))

    return {
        "samples": int(n),
        "faults": int(m),
        "fault_ratio": float(m / n),
        "PoBL@10%": pobl10,
        "RAUC": rauc,
        "AUC-ROC": auc,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--output_root", required=True)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_root = Path(args.output_root)

    results = {}
    print("=" * 88)
    print("CIFAR-10 | VGG-16 | STABLE ADVERSARIAL FINE-TUNING")
    print("=" * 88)

    for noise in NOISES:
        run_root = (
            output_root / noise / "VGG" / "seed_42" / "uniform_n1"
        )
        gt_file = (
            data_root / noise / "CIFAR10" / "train" / "name2isfault.json"
        )
        result = evaluate_one(run_root, gt_file)
        results[noise] = result

        print(f"\n{noise}")
        print(f"Samples      : {result['samples']}")
        print(f"Faults       : {result['faults']}")
        print(f"Fault ratio  : {result['fault_ratio']:.2%}")
        print(f"PoBL@10%     : {result['PoBL@10%']:.4f}")
        print(f"RAUC         : {result['RAUC']:.4f}")
        print(f"AUC-ROC      : {result['AUC-ROC']:.4f}")

    summary_file = output_root / "cifar10_vgg_stable_metrics.json"
    output_root.mkdir(parents=True, exist_ok=True)
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 88)
    print(f"Saved summary: {summary_file}")
    print("=" * 88)


if __name__ == "__main__":
    main()
