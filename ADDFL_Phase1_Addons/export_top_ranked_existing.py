#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Post-hoc export of top-ranked ADDFL samples from an existing run.

This script does NOT load models, extract features, train a detector, or rerank.
It only reads artifacts already produced by adversarial_phase1_rebuttal.py.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--train_noisy_root", required=True)
    ap.add_argument("--train_clean_root", required=True)
    ap.add_argument("--class_path", required=True)
    ap.add_argument("--top_fraction", type=float, default=0.10)
    ap.add_argument("--top_k", type=int, default=100)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    noisy_root = Path(args.train_noisy_root)
    clean_root = Path(args.train_clean_root)
    class_map = load_json(Path(args.class_path))
    id_to_name = {int(v): str(k) for k, v in class_map.items()}

    pairs = load_json(run_dir / "noManual_sorted_score_list.json")
    features = np.asarray(load_json(run_dir / "full_Feature.json"), dtype=np.float32)
    paths = load_json(run_dir / "image_list.json")
    observed_labels = load_json(run_dir / "gt_list.json")

    if not (len(pairs) == len(features) == len(paths) == len(observed_labels)):
        raise RuntimeError("Ranking/features/paths/labels have inconsistent lengths.")
    if not (0 < args.top_fraction <= 1):
        raise ValueError("top_fraction must be in (0,1].")

    # Build clean filename -> original class index. Duplicate basenames are marked ambiguous.
    original_index = {}
    for class_name, label in class_map.items():
        cdir = clean_root / class_name
        if not cdir.is_dir():
            continue
        for p in cdir.iterdir():
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                original_index.setdefault(p.name, []).append((int(label), str(p.resolve())))

    fault_file = noisy_root / "name2isfault.json"
    fault_map = load_json(fault_file) if fault_file.is_file() else {}
    fault_map = {str(k).replace("\\", "/"): int(v) for k, v in fault_map.items()}

    def fault_for(rel):
        rel = str(rel).replace("\\", "/")
        if rel in fault_map:
            return fault_map[rel]
        return fault_map.get(Path(rel).name)

    # Ranking pairs are sorted descending. Validate this before export.
    pair_paths = [str(x[0]).replace("\\", "/") for x in pairs]
    pair_scores = np.asarray([float(x[1]) for x in pairs], dtype=np.float64)
    if pair_paths != [str(x).replace("\\", "/") for x in paths]:
        # Some historical runs store the same paths in a different order; use ranking paths
        # and match feature rows by the original image_list index.
        path_to_idx = {str(p).replace("\\", "/"): i for i, p in enumerate(paths)}
        if len(path_to_idx) != len(paths):
            raise RuntimeError("Duplicate paths in image_list; cannot safely align ranking.")
        order = np.asarray([path_to_idx[p] for p in pair_paths], dtype=np.int64)
    else:
        order = np.arange(len(paths), dtype=np.int64)
    if np.any(pair_scores[:-1] < pair_scores[1:]):
        raise RuntimeError("Saved ranking scores are not in descending order.")

    c = len(class_map)
    scalar = 3 * c

    def make_record(rank, row_idx, score, relpath):
        rel = str(relpath).replace("\\", "/")
        basename = Path(rel).name
        observed = int(observed_labels[row_idx])
        matches = original_index.get(basename, [])
        original_label = matches[0][0] if len(matches) == 1 else None
        original_path = matches[0][1] if len(matches) == 1 else None
        feat = features[row_idx]
        pc = feat[:c]
        pa = feat[2*c:3*c]
        clean_pred, adv_pred = int(np.argmax(pc)), int(np.argmax(pa))
        fault = fault_for(rel)
        return {
            "rank": int(rank),
            "relative_path": rel,
            "sample_path": str((noisy_root / rel).resolve()),
            "original_clean_image_path": original_path,
            "suspiciousness_score": float(score),
            "is_fault": None if fault is None else int(fault),
            "observed_label": observed,
            "observed_label_name": id_to_name.get(observed),
            "original_label": original_label,
            "original_label_name": id_to_name.get(original_label) if original_label is not None else None,
            "original_label_candidates": [int(x[0]) for x in matches] if len(matches) > 1 else [],
            "is_label_mismatch": bool(original_label != observed) if original_label is not None else None,
            "clean_prediction": clean_pred,
            "clean_prediction_name": id_to_name.get(clean_pred),
            "clean_confidence": float(np.max(pc)),
            "adv_prediction": adv_pred,
            "adv_prediction_name": id_to_name.get(adv_pred),
            "adv_confidence": float(np.max(pa)),
            "prediction_agreement": bool(feat[scalar + 10] > 0.5),
            "probability_l2": float(feat[scalar + 6]),
            "clean_loss": float(feat[scalar]),
            "adv_loss": float(feat[scalar + 1]),
            "clean_entropy": float(feat[scalar + 2]),
            "adv_entropy": float(feat[scalar + 3]),
            "confidence_difference_adv_minus_clean": float(feat[scalar + 9]),
        }

    n = len(order)
    top_n = min(n, max(1, math.ceil(n * args.top_fraction)))
    top_k = min(n, args.top_k)
    top10 = [make_record(i + 1, int(order[i]), pair_scores[i], pair_paths[i]) for i in range(top_n)]
    topk = [make_record(i + 1, int(order[i]), pair_scores[i], pair_paths[i]) for i in range(top_k)]

    def save(stem, rows):
        with open(run_dir / f"{stem}.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)
        if rows:
            with open(run_dir / f"{stem}.csv", "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

    save("top_ranked_samples_top10pct", top10)
    save(f"top_ranked_samples_top{top_k}", topk)

    all_faults = [fault_for(p) for p in paths]
    all_faults = [int(v) for v in all_faults if v is not None]
    top_faults = [r["is_fault"] for r in top10 if r["is_fault"] is not None]
    summary = {
        "num_samples": n,
        "top_fraction": args.top_fraction,
        "num_top_samples": top_n,
        "num_top_samples_with_fault_annotation": len(top_faults),
        "faults_in_top_fraction": int(sum(top_faults)),
        "total_faults_in_pool": int(sum(all_faults)),
        "precision_at_top_fraction": float(sum(top_faults) / len(top_faults)) if top_faults else None,
        "recall_at_top_fraction": float(sum(top_faults) / sum(all_faults)) if all_faults and sum(all_faults) else None,
        "fault_annotation_file": str(fault_file) if fault_file.is_file() else None,
        "note": "Post-hoc annotations only; no model, detector, or ranking was rerun.",
    }
    with open(run_dir / "top_ranked_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Recompute ranking metrics from the saved ranking only (no model rerun).
    y_values = [fault_for(p) for p in paths]
    if all(v is not None for v in y_values) and 0 < sum(int(v) for v in y_values) < len(y_values):
        y = np.asarray(y_values, dtype=np.int64)
        ranked_y = y[order]
        scores_original_order = np.empty(len(y), dtype=np.float64)
        scores_original_order[order] = pair_scores
        n, m = len(y), int(y.sum())
        k10 = max(1, math.ceil(0.10 * n))
        faults_top10 = int(ranked_y[:k10].sum())
        observed_curve, ideal_curve = [], []
        ideal_y = np.sort(y)[::-1]
        for pct in range(101):
            k = int((pct / 100.0) * n)
            observed_curve.append(float(ranked_y[:k].sum() / m))
            ideal_curve.append(float(ideal_y[:k].sum() / m))
        denom = float(np.trapz(ideal_curve, np.arange(101)))
        metrics = {
            "status": "ok",
            "num_samples": n,
            "num_faults": m,
            "fault_ratio": float(m / n),
            "PoBL_at_10_percent": float(faults_top10 / m),
            "Precision_at_10_percent": float(faults_top10 / k10),
            "RAUC": float(np.trapz(observed_curve, np.arange(101)) / denom) if denom > 0 else None,
            "AUC_ROC": float(roc_auc_score(y, scores_original_order)),
            "APFD": float(1.0 - (np.flatnonzero(ranked_y == 1).sum() / (n * m)) + (1.0 / (2.0 * n))),
            "note": "Post-hoc metrics from saved ranking; no model or detector was rerun.",
        }
    else:
        metrics = {"status": "skipped_missing_or_invalid_fault_annotations"}
    with open(run_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(json.dumps({"top_ranked_summary": summary, "evaluation_metrics": metrics}, indent=2, ensure_ascii=False))
    print("Saved top-ranked sample CSV/JSON files in:", run_dir)


if __name__ == "__main__":
    main()
