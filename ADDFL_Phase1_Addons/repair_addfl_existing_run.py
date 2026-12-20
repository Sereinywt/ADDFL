import json
import csv
import math
import argparse
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score

def load(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def norm(p):
    return str(p).replace("\\", "/").lstrip("./")

parser = argparse.ArgumentParser()
parser.add_argument("--run_dir", required=True)
parser.add_argument("--top_fraction", type=float, default=0.10)
parser.add_argument("--top_k", type=int, default=100)
args = parser.parse_args()

root = Path(args.run_dir)
cfg = load(root / "run_config.json")

ranking = load(root / "noManual_sorted_score_list.json")
paths = [norm(x[0]) for x in ranking]
scores = np.array([float(x[1]) for x in ranking])

assert len(paths) > 0
assert len(set(paths)) == len(paths)
assert np.all(scores[:-1] >= scores[1:])

n = len(paths)

noisy_root = Path(cfg["train_noisy_root"])
clean_root = Path(cfg["train_clean_root"])
fault_file = noisy_root / "name2isfault.json"

raw = load(fault_file)
fault_map = {norm(k): int(v) for k, v in raw.items()}

basename_map = {}
for k, v in fault_map.items():
    basename_map.setdefault(Path(k).name, set()).add(v)

def get_fault(p):
    p = norm(p)
    if p in fault_map:
        return fault_map[p]
    values = basename_map.get(Path(p).name, set())
    if len(values) == 1:
        return next(iter(values))
    raise RuntimeError(f"Cannot safely match fault annotation: {p}")

y = np.array([get_fault(p) for p in paths], dtype=np.int64)
m = int(y.sum())

if not 0 < m < n:
    raise RuntimeError("Invalid fault annotation counts")

# Evaluation: same metric definitions as the original implementation.
top_n = max(1, math.ceil(0.10 * n))
faults_top = int(y[:top_n].sum())

ideal = np.sort(y)[::-1]
observed_curve, ideal_curve = [], []

for pct in range(101):
    k = int(pct / 100 * n)
    observed_curve.append(y[:k].sum() / m)
    ideal_curve.append(ideal[:k].sum() / m)

x = np.arange(101)
rauc = np.trapz(observed_curve, x) / np.trapz(ideal_curve, x)
auc = roc_auc_score(y, scores)

positions = np.flatnonzero(y == 1)
apfd = 1 - positions.sum() / (n * m) + 1 / (2 * n)

metrics = {
    "status": "ok",
    "num_samples": n,
    "num_faults": m,
    "fault_ratio": m / n,
    "top_10_percent_count": top_n,
    "faults_in_top_10_percent": faults_top,
    "PoBL_at_10_percent": float(faults_top / m),
    "Precision_at_10_percent": float(faults_top / top_n),
    "RAUC": float(rauc),
    "AUC_ROC": float(auc),
    "APFD": float(apfd),
    "fault_annotation_file": str(fault_file),
    "note": "Post-hoc evaluation using the saved ranking."
}

# Optional original features for detailed sample analysis.
image_file = root / "image_list.json"
gt_file = root / "gt_list.json"
feature_file = root / "full_Feature.json"

image_list = [norm(p) for p in load(image_file)] if image_file.exists() else []
gt_list = load(gt_file) if gt_file.exists() else []
features = (
    np.asarray(load(feature_file), dtype=np.float32)
    if feature_file.exists() and image_list else None
)

idx_map = {p: i for i, p in enumerate(image_list)}

if len(idx_map) != len(image_list):
    raise RuntimeError("Duplicate paths in image_list.json")

if features is not None:
    if features.ndim != 2 or len(features) != len(image_list):
        raise RuntimeError("Feature and image-list dimensions do not match")

if gt_list and len(gt_list) != len(image_list):
    raise RuntimeError("gt_list and image_list dimensions do not match")

class_map = load(Path(cfg["class_path"]))
id_to_name = {int(v): str(k) for k, v in class_map.items()}
class_to_id = {str(k): int(v) for k, v in class_map.items()}
C = len(class_map)

# Original clean image lookup.
original_index = {}
for cname, label in class_map.items():
    folder = clean_root / str(cname)
    if folder.exists():
        for fp in folder.iterdir():
            if fp.suffix.lower() in {
                ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
            }:
                original_index.setdefault(fp.name, []).append(
                    (int(label), str(fp.resolve()))
                )

def make_record(rank):
    p = paths[rank]
    idx = idx_map.get(p)
    observed = (
        int(gt_list[idx]) if idx is not None and gt_list
        else class_to_id.get(Path(p).parent.name)
    )

    matches = original_index.get(Path(p).name, [])
    original_label = matches[0][0] if len(matches) == 1 else None

    rec = {
        "rank": rank + 1,
        "relative_path": p,
        "sample_path": str((noisy_root / p).resolve()),
        "original_clean_image_path": (
            matches[0][1] if len(matches) == 1 else None
        ),
        "suspiciousness_score": float(scores[rank]),
        "is_fault": int(y[rank]),
        "observed_label": observed,
        "observed_label_name": id_to_name.get(observed),
        "original_label": original_label,
        "original_label_name": id_to_name.get(original_label),
        "is_label_mismatch": (
            bool(original_label != observed)
            if original_label is not None and observed is not None
            else None
        )
    }

    if features is not None and idx is not None:
        row = features[idx]
        if row.shape[0] == 3 * C + 11:
            s = 3 * C
            pc = row[:C]
            pa = row[2*C:3*C]
            cp, ap = int(np.argmax(pc)), int(np.argmax(pa))

            rec.update({
                "clean_prediction": cp,
                "clean_prediction_name": id_to_name.get(cp),
                "clean_confidence": float(pc.max()),
                "adv_prediction": ap,
                "adv_prediction_name": id_to_name.get(ap),
                "adv_confidence": float(pa.max()),
                "prediction_agreement": bool(row[s+10] > 0.5),
                "probability_l2": float(row[s+6]),
                "clean_loss": float(row[s]),
                "adv_loss": float(row[s+1])
            })

    return rec

def save_records(name, records):
    with open(root / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    if records:
        with open(root / f"{name}.csv", "w",
                  newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

top_fraction = min(n, max(1, math.ceil(n * args.top_fraction)))
top_k = min(n, args.top_k)

top_records = [make_record(i) for i in range(top_fraction)]
top_k_records = [make_record(i) for i in range(top_k)]

save_records("top_ranked_samples_top10pct", top_records)
save_records(f"top_ranked_samples_top{top_k}", top_k_records)

summary = {
    "top_fraction": args.top_fraction,
    "num_samples": n,
    "num_top_samples": top_fraction,
    "num_top_samples_with_fault_annotation": top_fraction,
    "faults_in_top_fraction": sum(r["is_fault"] for r in top_records),
    "total_faults_in_pool": m,
    "precision_at_top_fraction": sum(r["is_fault"] for r in top_records) / top_fraction,
    "recall_at_top_fraction": sum(r["is_fault"] for r in top_records) / m,
    "feature_details_included": features is not None,
    "fault_annotation_file": str(fault_file)
}

for name, obj in [
    ("evaluation_metrics.json", metrics),
    ("top_ranked_summary.json", summary)
]:
    with open(root / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

print("\n" + "=" * 75)
print("ADDFL POST-HOC REPAIR COMPLETED")
print("=" * 75)
print("Samples:", n)
print("Faults:", m)
print("PoBL@10%:", f"{metrics['PoBL_at_10_percent']:.4f}")
print("RAUC:", f"{metrics['RAUC']:.4f}")
print("AUC-ROC:", f"{metrics['AUC_ROC']:.4f}")
print("Top 10% samples:", top_fraction)
print("Top-K samples:", top_k)
print("Feature details:", features is not None)
print("Output:", root)
print("=" * 75)
