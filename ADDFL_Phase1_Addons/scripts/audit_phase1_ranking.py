#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit fault-label coverage, ranking integrity, and simple feature baselines."""
import argparse, json, os, re
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

def read(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def norm(value):
    base = os.path.basename(str(value).replace("\\", "/"))
    m = re.search(r"__([0-9]+\.png)$", base, flags=re.IGNORECASE)
    return m.group(1) if m else base

def auc(y, score):
    score = np.asarray(score, dtype=float)
    if len(np.unique(y)) < 2 or not np.isfinite(score).all():
        return None
    return float(roc_auc_score(y, score))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--name2isfault", required=True)
    p.add_argument("--num_classes", type=int, default=10)
    a = p.parse_args()
    root = Path(a.run_dir)

    raw_map = read(a.name2isfault)
    norm_map = {}
    collisions = {}
    for k, v in raw_map.items():
        nk = norm(k)
        val = int(v is True or str(v).lower() in ("1", "true"))
        if nk in norm_map and norm_map[nk] != val:
            collisions.setdefault(nk, []).append((k, val))
        elif nk in norm_map:
            collisions.setdefault(nk, []).append((k, val))
        norm_map[nk] = val

    paths = read(root / "image_list.json")
    gt = np.asarray(read(root / "gt_list.json"), dtype=int)
    feat = np.asarray(read(root / "full_Feature.json"), dtype=float)
    ranked = read(root / "noManual_sorted_score_list.json")
    raw_scores = np.asarray(read(root / "ranking_scores.json"), dtype=float)

    names = [norm(x) for x in paths]
    ranked_names = [norm(x[0]) for x in ranked]
    ranked_scores = np.asarray([float(x[1]) for x in ranked], dtype=float)

    missing = [n for n in names if n not in norm_map]
    duplicate_names = len(names) - len(set(names))
    duplicate_ranked = len(ranked_names) - len(set(ranked_names))
    extra = sorted(set(norm_map) - set(names))
    labels = np.asarray([norm_map[n] for n in names if n in norm_map], dtype=int)

    if len(missing):
        raise RuntimeError(
            f"Fault-label mapping incomplete: {len(missing)} / {len(names)} paths missing. "
            f"Examples: {missing[:10]}"
        )
    if len(labels) != len(paths):
        raise RuntimeError("Mapped labels and image paths have different lengths.")
    if len(paths) != len(feat) or len(paths) != len(raw_scores):
        raise RuntimeError("Feature/path/ranking-score lengths do not match.")
    if len(ranked) != len(paths):
        raise RuntimeError("Ranked list length differs from feature pool length.")

    # Check sorted list is exactly the raw score list sorted by descending score.
    score_by_path = {str(p).replace("\\", "/"): float(s) for p, s in zip(paths, raw_scores)}
    max_score_reorder_error = 0.0
    for pth, sc in ranked:
        key = str(pth).replace("\\", "/")
        if key not in score_by_path:
            raise RuntimeError(f"Ranked path not found in image_list: {pth}")
        max_score_reorder_error = max(max_score_reorder_error, abs(float(sc)-score_by_path[key]))

    n = len(labels)
    m = int(labels.sum())
    k = max(1, int(np.ceil(0.10*n)))
    order = np.argsort(-raw_scores)
    top_faults = int(labels[order[:k]].sum())
    metrics = {
        "n": n,
        "faults": m,
        "fault_ratio": float(m/n),
        "mapping_raw_entries": len(raw_map),
        "mapping_normalized_unique": len(norm_map),
        "mapping_collisions": len(collisions),
        "missing_mapping_paths": len(missing),
        "extra_mapping_keys": len(extra),
        "duplicate_feature_basenames": duplicate_names,
        "duplicate_ranked_basenames": duplicate_ranked,
        "ranked_list_matches_raw_scores_max_abs_error": max_score_reorder_error,
        "top10_count": k,
        "faults_in_top10": top_faults,
        "fault_recall_at_10pct": float(top_faults/m) if m else None,
        "fault_precision_at_10pct": float(top_faults/k),
        "auc_roc": auc(labels, raw_scores),
        "auc_roc_reversed_score": auc(labels, -raw_scores),
    }

    c = a.num_classes
    if feat.shape[1] != 3*c + 11:
        raise RuntimeError(f"Unexpected feature shape {feat.shape}; expected (*,{3*c+11}).")
    row = np.arange(n)
    p_clean_obs = feat[row, gt]
    p_adv_obs = feat[row, 2*c + gt]
    baselines = {
        "clean_loss": feat[:, 3*c],
        "adv_loss": feat[:, 3*c+1],
        "clean_entropy": feat[:, 3*c+2],
        "adv_entropy": feat[:, 3*c+3],
        "negative_clean_confidence": -feat[:, 3*c+4],
        "negative_adv_confidence": -feat[:, 3*c+5],
        "clean_probability_on_observed_label_negative": -p_clean_obs,
        "adv_probability_on_observed_label_negative": -p_adv_obs,
        "clean_adv_probability_l2": feat[:, 3*c+6],
        "adv_minus_clean_loss": feat[:, 3*c+7],
        "adv_minus_clean_entropy": feat[:, 3*c+8],
        "clean_minus_adv_confidence": -feat[:, 3*c+9],
    }
    baseline_aucs = {name: auc(labels, value) for name, value in baselines.items()}
    metrics["simple_feature_baseline_auc"] = baseline_aucs
    metrics["onehot_label_matches_gt_rate"] = float(
        np.mean(np.argmax(feat[:, c:2*c], axis=1) == gt)
    )
    metrics["notes"] = [
        "Ranking metrics are valid only if mapping coverage is complete and normalized names are unique.",
        "Simple feature AUCs are diagnostic baselines, not replacements for the ADDFL ranking.",
        "The current ranking is evaluated on the injected noisy training pool; the separate clean-hard diagnostic is still required."
    ]

    out = root / "fault_ranking_audit.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("[SAVED]", out)

if __name__ == "__main__":
    main()
