import json
import csv
import zipfile
from pathlib import Path
from collections import defaultdict
from statistics import mean

ROOT = Path(
    "/root/autodl-tmp/ywt/phase1_outputs_rebuttal_timed_adv10"
)

if not ROOT.exists():
    raise FileNotFoundError(ROOT)

def load_json(path):
    if not path.exists():
        return {}
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print("[WARNING]", path, e)
        return {}

def val(d, key):
    x = d.get(key)
    return x if isinstance(x, (int, float)) else None

# Discover all experimental output directories.
dirs = set()
for filename in (
    "run_config.json",
    "phase1_time.json",
    "evaluation_metrics.json",
):
    dirs.update(p.parent for p in ROOT.rglob(filename))

rows = []

for d in sorted(dirs):
    cfg = load_json(d / "run_config.json")
    timing = load_json(d / "phase1_time.json")
    evaluation = load_json(d / "evaluation_metrics.json")
    top = load_json(d / "top_ranked_summary.json")
    diag = load_json(d / "model_diagnostics.json")
    stable = load_json(d / "stable_training_summary.json")

    parts = d.relative_to(ROOT).parts

    dataset = cfg.get("dataset_name", parts[0] if len(parts)>0 else "")
    noise = cfg.get("noise_type", parts[1] if len(parts)>1 else "")
    model = cfg.get("model_name", parts[2] if len(parts)>2 else "")

    stable_t = stable.get("timing", {})
    clean_test = stable.get("clean_test", {})
    adv_test = stable.get("adv_test", {})

    status = (
        "COMPLETED"
        if timing and evaluation.get("status") == "ok"
        else "INCOMPLETE"
    )

    row = {
        "Dataset": dataset,
        "Noise": noise,
        "Model": model,
        "Seed": cfg.get("seed", 42),
        "Proxy": cfg.get("proxy_type", "unknown"),
        "K": cfg.get("proxy_per_class", ""),
        "Epochs": cfg.get("adv_epochs", ""),
        "Feature_Dim": diag.get("feature_dimension", ""),
        "Samples": evaluation.get("num_samples", ""),
        "Faults": evaluation.get("num_faults", ""),
        "Fault_Ratio": val(evaluation, "fault_ratio"),
        "RAUC": val(evaluation, "RAUC"),
        "AUC_ROC": val(evaluation, "AUC_ROC"),
        "APFD": val(evaluation, "APFD"),
        "PoBL_10": val(evaluation, "PoBL_at_10_percent"),
        "Precision_10": val(evaluation, "Precision_at_10_percent"),
        "Top10_Recall": val(top, "recall_at_top_fraction"),
        "Prediction_Disagreement": diag.get(
            "prediction_disagreement_rate"
        ),
        "Mean_Probability_L2": diag.get("mean_probability_l2"),

        "Stage1_s": val(
            timing, "stage_1_adversarial_model_generation_s"
        ),
        "Stage2_s": val(
            timing, "stage_2_feature_extraction_s"
        ),
        "Stage3_s": val(
            timing, "stage_3_detector_training_s"
        ),
        "Stage4_s": val(
            timing, "stage_4_suspiciousness_ranking_s"
        ),
        "Pipeline_Total_s": val(timing, "total_s"),

        "Adv_Model_Source": timing.get("adv_model_source", ""),

        "VGG_Clean_Accuracy": clean_test.get("accuracy"),
        "VGG_Adv_Accuracy": adv_test.get("accuracy"),
        "VGG_PGD_Time_s": val(
            stable_t, "pgd_adversarial_example_generation_s"
        ),
        "VGG_Finetuning_Time_s": val(
            stable_t, "adversarial_finetuning_excluding_pgd_s"
        ),
        "VGG_Training_Loop_s": val(
            stable_t, "adversarial_training_loop_total_s"
        ),
        "VGG_Wall_Time_s": val(
            stable_t, "training_and_evaluation_wall_s"
        ),

        "Status": status,
        "Output_Dir": str(d),
    }

    if row["Pipeline_Total_s"] is not None:
        row["End_to_End_Total_s"] = (
            row["Pipeline_Total_s"]
            + (row["VGG_Wall_Time_s"] or 0)
        )
    else:
        row["End_to_End_Total_s"] = None

    rows.append(row)

if not rows:
    raise RuntimeError("No experiment summary JSON files found!")

columns = list(rows[0].keys())

# Detailed results
out_csv = ROOT / "ADDFL_adv10_all_results.csv"
with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)

# Overall and grouped statistics
completed = [r for r in rows if r["Status"] == "COMPLETED"]

metrics = [
    "RAUC", "AUC_ROC", "APFD",
    "PoBL_10", "Precision_10", "Top10_Recall"
]

time_cols = [
    "Stage1_s", "Stage2_s", "Stage3_s",
    "Stage4_s", "Pipeline_Total_s"
]

def avg(data, key):
    values = [
        float(r[key]) for r in data
        if isinstance(r.get(key), (int, float))
    ]
    return mean(values) if values else None

groups = defaultdict(list)
for r in completed:
    groups[(r["Dataset"], r["Model"])].append(r)

summary_path = ROOT / "ADDFL_adv10_group_summary.csv"
group_columns = (
    ["Dataset", "Model", "N"]
    + ["Mean_" + x for x in metrics]
    + ["Mean_" + x for x in time_cols]
)

with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=group_columns)
    writer.writeheader()

    for (ds, model), group in sorted(groups.items()):
        item = {"Dataset": ds, "Model": model, "N": len(group)}
        for key in metrics + time_cols:
            item["Mean_" + key] = avg(group, key)
        writer.writerow(item)

# Human-readable report
report = ROOT / "ADDFL_adv10_summary.txt"

with report.open("w", encoding="utf-8") as f:
    f.write("ADDFL PHASE-1 ADV10 EXPERIMENT SUMMARY\n")
    f.write("=" * 80 + "\n")
    f.write(f"Output root: {ROOT}\n")
    f.write(f"Discovered runs: {len(rows)}\n")
    f.write(f"Completed runs: {len(completed)}\n")
    f.write(f"Incomplete runs: {len(rows)-len(completed)}\n\n")

    f.write("[OVERALL MEAN METRICS]\n")
    for key in metrics:
        f.write(f"{key:25s}: {avg(completed,key)}\n")

    f.write("\n[FOUR-STAGE TIME]\n")
    for key in time_cols:
        values = [
            r[key] for r in completed
            if isinstance(r.get(key), (int, float))
        ]
        f.write(
            f"{key:25s}: "
            f"mean={mean(values) if values else None}, "
            f"sum={sum(values) if values else None}\n"
        )

    vgg = [
        r for r in completed
        if r["VGG_Wall_Time_s"] is not None
    ]
    f.write("\n[VGG SEPARATE ADVERSARIAL TRAINING]\n")
    f.write(f"VGG completed runs: {len(vgg)}\n")
    f.write(
        "Total VGG training wall time: "
        + str(sum(r["VGG_Wall_Time_s"] for r in vgg))
        + " s\n"
    )

    f.write("\n[ALL INDIVIDUAL EXPERIMENTS]\n")
    for r in rows:
        f.write(
            f"{r['Dataset']} | {r['Model']} | {r['Noise']} | "
            f"{r['Status']} | RAUC={r['RAUC']} | "
            f"AUC={r['AUC_ROC']} | Total={r['Pipeline_Total_s']} s\n"
        )

    f.write("\n[INCOMPLETE RUNS]\n")
    for r in rows:
        if r["Status"] != "COMPLETED":
            f.write(
                f"{r['Dataset']} | {r['Model']} | {r['Noise']} | "
                f"{r['Output_Dir']}\n"
            )

# Compact archive containing source summary JSON files
bundle = ROOT / "ADDFL_adv10_summary_bundle.zip"

with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
    for filename in (
        "run_config.json",
        "phase1_time.json",
        "evaluation_metrics.json",
        "top_ranked_summary.json",
        "model_diagnostics.json",
        "stable_training_summary.json",
    ):
        for p in ROOT.rglob(filename):
            z.write(p, p.relative_to(ROOT))

print("\n" + "=" * 65)
print("ADDFL ADV10 AGGREGATION FINISHED")
print("=" * 65)
print(f"Discovered: {len(rows)}")
print(f"Completed:  {len(completed)}")
print(f"Incomplete: {len(rows)-len(completed)}")

print("\nOverall mean:")
for key in metrics:
    print(f"{key:20s}: {avg(completed,key)}")

print("\nFiles generated:")
print(out_csv)
print(summary_path)
print(report)
print(bundle)
print("=" * 65)
