#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate a completed Phase-1 run without modifying its files."""
import argparse
import json
from pathlib import Path
import numpy as np


def read(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--num_classes", type=int, required=True)
    args = p.parse_args()
    root = Path(args.run_dir)
    required = [
        "full_Feature.json", "image_list.json", "gt_list.json",
        "gt_one_hot_list.json", "random_index.json",
        "noManual_results_list.json", "noManual_sorted_score_list.json",
        "model_diagnostics.json", "phase1_time.json", "run_config.json",
    ]
    missing = [x for x in required if not (root / x).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Phase-1 outputs: {missing}")

    features = np.asarray(read(root / "full_Feature.json"), dtype=float)
    paths = read(root / "image_list.json")
    labels = read(root / "gt_list.json")
    onehot = np.asarray(read(root / "gt_one_hot_list.json"), dtype=float)
    refs = read(root / "random_index.json")
    ranked = read(root / "noManual_sorted_score_list.json")
    diag = read(root / "model_diagnostics.json")

    expected_dim = 3 * args.num_classes + 11
    assert features.ndim == 2 and features.shape[1] == expected_dim, (features.shape, expected_dim)
    assert len(paths) == len(features) == len(labels) == len(onehot)
    assert onehot.shape == (len(features), args.num_classes)
    assert len(refs) == args.num_classes
    assert len(ranked) == len(features)
    assert len(set(paths)) == len(paths), "Duplicate relative paths detected in feature list."
    assert diag["clean_parameter_change_max_abs"] <= 1e-10
    assert diag.get("clean_state_change_max_abs", 0.0) <= 1e-10
    assert diag["clean_adv_parameter_l2"] > 1e-10
    scores = [float(x[1]) for x in ranked]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)), "Ranking is not descending."

    print("[PASS] Phase-1 output integrity checks")
    print(f"  samples={len(features)} feature_dim={features.shape[1]} classes={args.num_classes}")
    print(f"  clean_adv_parameter_l2={diag['clean_adv_parameter_l2']:.8g}")
    print(f"  prediction_disagreement_rate={diag['prediction_disagreement_rate']:.6f}")
    print(f"  mean_probability_l2={diag['mean_probability_l2']:.6f}")


if __name__ == "__main__":
    main()
