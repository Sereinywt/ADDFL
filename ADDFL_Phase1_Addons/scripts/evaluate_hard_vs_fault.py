#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate ADDFL ranking on the controlled clean-hard vs faulty diagnostic pool."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True, help="Phase1 output_dir")
    p.add_argument("--manifest", required=True, help="Diagnostic pool manifest.json")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    manifest = load_json(args.manifest)
    score_pairs = load_json(run_dir / "noManual_sorted_score_list.json")
    scores_by_path = {str(path).replace("\\", "/"): float(score) for path, score in score_pairs}
    manifest_by_path = {x["relative_path"].replace("\\", "/"): x for x in manifest}
    rows = []
    for path, item in manifest_by_path.items():
        if path not in scores_by_path:
            continue
        row = dict(item)
        row["score"] = scores_by_path[path]
        row["relative_path"] = path
        rows.append(row)

    if not rows:
        raise RuntimeError("No overlap between manifest paths and ranking paths.")

    ranked = sorted(rows, key=lambda x: x["score"], reverse=True)
    k = max(1, int(math.ceil(0.10 * len(ranked))))
    top_paths = {x["relative_path"] for x in ranked[:k]}
    total_faults = sum(int(x["is_fault"]) for x in rows)
    top_faults = sum(int(x["is_fault"]) for x in ranked[:k])
    fault_precision = top_faults / k
    fault_recall = top_faults / total_faults if total_faults else float("nan")

    group_names = ["Clean-Easy", "Clean-Hard", "Clean-Misclassified", "Label-Fault", "Input-Fault"]
    group_rows = []
    for group in group_names:
        selected = [x for x in rows if x["group"] == group]
        if not selected:
            continue
        scores = np.asarray([x["score"] for x in selected], dtype=float)
        top_count = sum(x["relative_path"] in top_paths for x in selected)
        group_rows.append({
            "group": group,
            "count": len(selected),
            "mean_score": float(scores.mean()),
            "std_score": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
            "median_score": float(np.median(scores)),
            "selected_in_global_top10": int(top_count),
            "group_top10_selection_rate": float(top_count / len(selected)),
        })

    fault_vs_hard = [x for x in rows if x["is_fault"] == 1 or x["group"] == "Clean-Hard"]
    y_true = np.asarray([int(x["is_fault"]) for x in fault_vs_hard], dtype=int)
    y_score = np.asarray([x["score"] for x in fault_vs_hard], dtype=float)
    auc_fault_vs_hard = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else float("nan")

    all_y = np.asarray([int(x["is_fault"]) for x in rows], dtype=int)
    all_s = np.asarray([x["score"] for x in rows], dtype=float)
    auc_all = float(roc_auc_score(all_y, all_s)) if len(np.unique(all_y)) == 2 else float("nan")
    clean_hard = [x for x in rows if x["group"] == "Clean-Hard"]
    clean_hard_top10_rate = (
        sum(x["relative_path"] in top_paths for x in clean_hard) / len(clean_hard)
        if clean_hard else float("nan")
    )

    summary = {
        "num_ranked_samples": len(rows),
        "top10_cutoff_count": k,
        "num_faults": total_faults,
        "fault_precision_at_10pct": float(fault_precision),
        "fault_recall_at_10pct": float(fault_recall),
        "clean_hard_selection_rate_in_global_top10": float(clean_hard_top10_rate),
        "auc_fault_vs_clean_hard": auc_fault_vs_hard,
        "auc_fault_vs_all_clean_groups": auc_all,
        "interpretation_note": (
            "auc_fault_vs_clean_hard directly compares Label-Fault/Input-Fault against correctly classified "
            "Clean-Hard samples. The global top-10% selection rate is descriptive, not a standalone FPR estimate."
        ),
    }
    with open(run_dir / "hard_vs_fault_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(run_dir / "hard_vs_fault_groups.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(group_rows[0].keys()) if group_rows else [])
        if group_rows:
            writer.writeheader()
            writer.writerows(group_rows)

    # Score distribution figure (optional dependency).
    try:
        import matplotlib.pyplot as plt
        plot_groups = [g for g in group_names if any(x["group"] == g for x in rows)]
        data = [[x["score"] for x in rows if x["group"] == g] for g in plot_groups]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(plot_groups) + 1), plot_groups)
        ax.set_ylabel("ADDFL fault-likelihood score")
        ax.set_title("ADDFL scores: clean difficulty vs. injected data faults")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(run_dir / "hard_vs_fault_score_distribution.png", dpi=220)
        plt.close(fig)
    except Exception as exc:
        print(f"[WARN] Could not create score plot: {exc}")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[DONE] Results saved under {run_dir}")


if __name__ == "__main__":
    main()
