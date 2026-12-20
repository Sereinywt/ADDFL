#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect the per-variant ranking metrics into one CSV table."""
import argparse, csv, json
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_dir", required=True)
    p.add_argument("--output_csv", default=None)
    args = p.parse_args()
    base = Path(args.base_dir)
    out = Path(args.output_csv) if args.output_csv else base / "proxy_ablation_summary.csv"
    rows = []
    for run_dir in sorted(x for x in base.iterdir() if x.is_dir()):
        metric_file = run_dir / "fault_ranking_metrics.json"
        if not metric_file.is_file():
            continue
        with open(metric_file, encoding="utf-8") as f:
            metrics = json.load(f)
        rows.append({
            "variant": run_dir.name,
            "n": metrics.get("n"),
            "faults": metrics.get("faults"),
            "PoBL@10%": metrics.get("PoBL@10%"),
            "RAUC": metrics.get("RAUC"),
            "APFD": metrics.get("APFD"),
            "AUC-ROC": metrics.get("AUC-ROC"),
        })
    if not rows:
        raise RuntimeError(f"No fault_ranking_metrics.json files found under {base}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[DONE] Wrote {len(rows)} variants to {out}")

if __name__ == "__main__":
    main()
