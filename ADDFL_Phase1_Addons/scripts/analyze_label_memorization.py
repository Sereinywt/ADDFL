#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze whether the Adv model predicts the observed noisy label on faulty training samples."""
import argparse
import csv
import json
import os
import re
from pathlib import Path

import numpy as np


def read(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True, help="Phase-1 run whose feature_root is the noisy training set")
    p.add_argument("--train_clean_root", required=True, help="OriginalTrainData/<dataset>/train")
    p.add_argument("--name2isfault", required=True)
    p.add_argument("--class_path", required=True)
    p.add_argument("--confidence_threshold", type=float, default=0.8)
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    paths = read(run_dir / "image_list.json")
    labels = np.asarray(read(run_dir / "gt_list.json"), dtype=int)
    features = np.asarray(read(run_dir / "full_Feature.json"), dtype=float)
    class_map = read(args.class_path)
    num_classes = len(class_map)
    if features.shape[1] != 3 * num_classes + 11:
        raise RuntimeError("Unexpected feature dimension; check the run's class count and feature format.")

    fault_raw = read(args.name2isfault)
    def norm_name(value):
        base = os.path.basename(str(value).replace("\\", "/"))
        match = re.search(r"__([0-9]+\.png)$", base, flags=re.IGNORECASE)
        return match.group(1) if match else base
    fault_map = {norm_name(k): int(v is True or str(v).lower() in ("1", "true"))
                 for k, v in fault_raw.items()}

    # Map clean training filenames to their original class IDs.
    basename_to_labels = {}
    for class_name, class_id in class_map.items():
        class_dir = Path(args.train_clean_root) / class_name
        if not class_dir.is_dir():
            continue
        for file in class_dir.iterdir():
            if file.is_file() and file.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
                basename_to_labels.setdefault(file.name, set()).add(int(class_id))

    rows = []
    clean_prob = features[:, :num_classes]
    adv_prob = features[:, 2 * num_classes:3 * num_classes]
    for i, relpath in enumerate(paths):
        basename = norm_name(relpath)
        if fault_map.get(basename, 0) != 1:
            continue
        original_labels = basename_to_labels.get(basename, set())
        if len(original_labels) != 1:
            true_label = None
        else:
            true_label = next(iter(original_labels))
        observed_label = int(labels[i])
        is_label_changed = (true_label is not None and true_label != observed_label)
        if not is_label_changed:
            continue

        clean_pred = int(np.argmax(clean_prob[i]))
        adv_pred = int(np.argmax(adv_prob[i]))
        adv_observed_conf = float(adv_prob[i, observed_label])
        clean_observed_conf = float(clean_prob[i, observed_label])
        memorized = bool(adv_pred == observed_label and adv_observed_conf >= args.confidence_threshold)
        rows.append({
            "relative_path": relpath,
            "true_label": true_label,
            "observed_noisy_label": observed_label,
            "clean_prediction": clean_pred,
            "adv_prediction": adv_pred,
            "clean_probability_on_noisy_label": clean_observed_conf,
            "adv_probability_on_noisy_label": adv_observed_conf,
            "adv_predicts_noisy_label": int(adv_pred == observed_label),
            "adv_memorized_noisy_label": int(memorized),
        })

    if not rows:
        raise RuntimeError(
            "No label-flipped fault samples could be matched to the clean training set by basename. "
            "Check name2isfault keys and whether the noise generator preserved original filenames."
        )

    summary = {
        "num_matched_label_faults": len(rows),
        "adv_predicts_noisy_label_rate": float(np.mean([x["adv_predicts_noisy_label"] for x in rows])),
        "adv_memorized_noisy_label_rate": float(np.mean([x["adv_memorized_noisy_label"] for x in rows])),
        "mean_clean_probability_on_noisy_label": float(np.mean([x["clean_probability_on_noisy_label"] for x in rows])),
        "mean_adv_probability_on_noisy_label": float(np.mean([x["adv_probability_on_noisy_label"] for x in rows])),
        "confidence_threshold": args.confidence_threshold,
        "definition": "Adv memorization proxy = Adv argmax equals the observed noisy label and its probability is at least the configured threshold.",
    }
    with open(run_dir / "label_memorization_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(run_dir / "label_memorization_samples.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
