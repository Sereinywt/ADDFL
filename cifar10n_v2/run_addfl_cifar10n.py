#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CIFAR-10N ADDFL runner.

Defaults are intentionally ADDFL-only, ResNet18, seed 42, and all five
CIFAR-10N human-noise settings. Each noise setting gets its own independently
trained (or manifest-verified reused) clean/base checkpoint and its own ADDFL
working directory. Child-process output is streamed to the terminal and saved
to the corresponding log file.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from evaluate import evaluate


HERE = Path(__file__).resolve().parent

METHODS = [
    "CleanLab",
    "SimiFeat",
    "NCNV",
    "DIF",
    "DeepGini",
    "DFauLo",
    "ADDFL",
    "Random",
    "Uncertainty",
]

NOISES = [
    "aggre_label",
    "random_label1",
    "random_label2",
    "random_label3",
    "worse_label",
]

SUMMARY_FIELDS = [
    "noise",
    "model",
    "seed",
    "method",
    "status",
    "wall_s",
    "pipeline_s",
    "train_s",
    "PoBL10",
    "PoBL20",
    "PoBL50",
    "RAUC",
    "APFD",
    "ROC_AUC",
    "error",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run independent CIFAR-10N fault-localization experiments."
    )
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True)

    # ADDFL is the default to prevent accidentally launching all baselines.
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["ADDFL"],
        choices=METHODS,
    )
    parser.add_argument(
        "--noises",
        nargs="+",
        default=NOISES,
        choices=NOISES,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["ResNet18"],
        choices=["ResNet18", "VGG"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--reference-per-class", type=int, default=10)
    parser.add_argument("--proxy-per-class", type=int, default=1)
    parser.add_argument(
        "--overwrite-method",
        action="store_true",
        help=(
            "Delete and rerun an existing method directory. "
            "Shared checkpoints are preserved."
        ),
    )
    parser.add_argument("--prepare-only", action="store_true")

    args = parser.parse_args()

    if args.reference_per_class < 1:
        parser.error("--reference-per-class must be >= 1")
    if args.proxy_per_class < 1:
        parser.error("--proxy-per-class must be >= 1")
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")

    return args


def execute(cmd, cwd, log_path, seed):
    """
    Execute a child process, streaming combined stdout/stderr to both:
      1. the current terminal;
      2. the specified log file.
    Returns (return_code, elapsed_seconds).
    """
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(seed)
    env["PYTHONUNBUFFERED"] = "1"
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
    env["PYTHONPATH"] = (
        str(HERE) + os.pathsep + env.get("PYTHONPATH", "")
    )

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    print("\n[COMMAND]", " ".join(map(str, cmd)), flush=True)
    print("[LOG]", log_path, flush=True)

    start = time.perf_counter()

    with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        process = subprocess.Popen(
            list(map(str, cmd)),
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()

        return_code = process.wait()

    elapsed = time.perf_counter() - start
    print(
        f"[PROCESS EXIT] code={return_code}, elapsed={elapsed:.2f}s",
        flush=True,
    )
    return return_code, elapsed


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def record_result(out_dir, row):
    """
    Upsert one summary row by (noise, model, seed, method).
    This prevents duplicate rows when a method is rerun with
    --overwrite-method.
    """
    summary_path = Path(out_dir) / "summary.csv"
    key_fields = ("noise", "model", "seed", "method")
    new_row = {field: row.get(field, "") for field in SUMMARY_FIELDS}

    existing_rows = []
    if summary_path.is_file():
        with summary_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_rows = list(reader)

    replaced = False
    for index, old_row in enumerate(existing_rows):
        same_key = all(
            str(old_row.get(k, "")) == str(new_row.get(k, ""))
            for k in key_fields
        )
        if same_key:
            existing_rows[index] = new_row
            replaced = True
            break

    if not replaced:
        existing_rows.append(new_row)

    tmp_path = summary_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(existing_rows)

    os.replace(tmp_path, summary_path)


def load_and_verify_shared(shared, expected_manifest):
    manifest_path = shared / "manifest.json"
    if not shared.is_dir():
        return False

    if not manifest_path.is_file():
        raise RuntimeError(
            f"Incomplete shared directory (manifest missing): {shared}\n"
            "Move this incomplete directory aside or remove it, then rerun."
        )

    actual_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if actual_manifest != expected_manifest:
        raise RuntimeError(
            "Existing shared checkpoint manifest mismatch.\n"
            f"Expected: {expected_manifest}\n"
            f"Actual:   {actual_manifest}\n"
            "Do not reuse a checkpoint from another noise/model/seed/epoch "
            "configuration."
        )

    required = [
        shared / "original.pth",
        shared / "classes.json",
        shared / "model_args.pth",
        shared / "train_time.json",
        shared / "truth.json",
        shared / "data" / "train",
        shared / "test",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise RuntimeError(
            "Shared checkpoint/data directory is incomplete:\n"
            + "\n".join(missing)
        )

    return True


def prepare_shared(noise, model, seed, args, out_dir, labels_path, label_hash):
    case_dir = out_dir / noise / model / f"seed_{seed}"
    case_dir.mkdir(parents=True, exist_ok=True)
    shared = case_dir / "shared"

    manifest = {
        "noise": noise,
        "model": model,
        "seed": seed,
        "epochs": args.epochs,
        "label_sha256": label_hash,
    }

    if shared.exists():
        load_and_verify_shared(shared, manifest)
        print(
            f"[SHARED] Reusing manifest-verified checkpoint: {shared}",
            flush=True,
        )
    else:
        # prepare_train.py locates CIFAR-10 raw files under:
        #   <out>/<noise>/raw_cifar/
        # Require the existing dataset (normally a symlink) so this run
        # cannot unexpectedly download the 170 MB archive again.
        raw_cifar = out_dir / noise / "raw_cifar"
        if not (raw_cifar / "cifar-10-batches-py").is_dir():
            raise FileNotFoundError(
                f"Existing CIFAR-10 raw data not found at {raw_cifar}. "
                "Create a symlink to your already-downloaded raw_cifar "
                "directory before starting this noise setting."
            )

        print(
            f"\n[BASE TRAIN] noise={noise}, model={model}, seed={seed}, "
            f"epochs={args.epochs}",
            flush=True,
        )
        command = [
            sys.executable,
            "-u",
            str(HERE / "prepare_train.py"),
            "--root",
            str(shared),
            "--labels",
            str(labels_path),
            "--project",
            str(HERE),
            "--noise",
            noise,
            "--model",
            model,
            "--seed",
            str(seed),
            "--epochs",
            str(args.epochs),
        ]

        return_code, _ = execute(
            command,
            HERE,
            case_dir / "train.log",
            seed,
        )
        if return_code != 0:
            raise SystemExit(
                f"Base-model training failed. See: {case_dir / 'train.log'}"
            )

        required_after_train = [
            shared / "original.pth",
            shared / "classes.json",
            shared / "model_args.pth",
            shared / "train_time.json",
            shared / "truth.json",
            shared / "data" / "train",
            shared / "test",
        ]
        missing = [str(p) for p in required_after_train if not p.exists()]
        if missing:
            raise RuntimeError(
                "prepare_train.py returned success but outputs are missing:\n"
                + "\n".join(missing)
            )

        write_json(shared / "manifest.json", manifest)
        print(f"[SHARED] Created: {shared}", flush=True)

    train_time_path = shared / "train_time.json"
    train_info = json.loads(train_time_path.read_text(encoding="utf-8"))
    if "seconds" not in train_info:
        raise RuntimeError(
            f"'seconds' missing from {train_time_path}: {train_info}"
        )

    return case_dir, shared, train_info


def build_addfl_command(
    work,
    shared,
    data_dir,
    model,
    seed,
    reference_per_class,
    proxy_per_class,
):
    # ADDFL's current parser accepts RealLabelNoiseAggre as its dataset
    # compatibility/noise-type option. The actual noise variant is supplied
    # through the independently prepared train_noisy_root for this run.
    return [
        sys.executable,
        "-u",
        str(HERE / "addfl.py"),
        "--dataset_name",
        "CIFAR10",
        "--noise_type",
        "RealLabelNoiseAggre",
        "--model_name",
        model,
        "--class_path",
        str(work / "classes.json"),
        "--model_args",
        str(work / "model_args.pth"),
        "--model_clean_path",
        str(work / "original.pth"),
        "--train_clean_root",
        str(data_dir / "train"),
        "--train_noisy_root",
        str(data_dir / "train"),
        "--test_root",
        str(shared / "test"),
        "--output_dir",
        str(work / "results"),
        "--model_cache_dir",
        str(work / "mutants"),
        "--seed",
        str(seed),
        "--proxy_type",
        "uniform",
        "--proxy_per_class",
        str(proxy_per_class),
        "--reference_per_class",
        str(reference_per_class),
        "--device",
        "cuda:0",
    ]


def run_one_method(
    noise,
    model,
    seed,
    method,
    args,
    out_dir,
    case_dir,
    shared,
    train_info,
):
    work = case_dir / method

    if work.exists():
        if not args.overwrite_method:
            raise FileExistsError(
                f"Method directory already exists: {work}\n"
                "Use a new --out directory, or pass --overwrite-method "
                "to remove and rerun this method only."
            )
        print(f"[OVERWRITE] Removing previous method directory: {work}")
        shutil.rmtree(work)

    work.mkdir(parents=True, exist_ok=False)

    data_dir = work / "CIFAR10"
    data_dir.mkdir(parents=True, exist_ok=True)

    source_train = shared / "data" / "train"
    if not source_train.is_dir():
        raise FileNotFoundError(f"Training data directory missing: {source_train}")

    # Each method receives its own physical copy of the image/label folder.
    # No feature, prediction, ranking, or detector output is copied.
    shutil.copytree(source_train, data_dir / "train")

    for filename in ("original.pth", "classes.json", "model_args.pth"):
        source = shared / filename
        if not source.is_file():
            raise FileNotFoundError(f"Required shared file missing: {source}")
        shutil.copy2(source, work / filename)

    test_parent = work / "dataset" / "OriginalTestData" / "CIFAR10"
    test_parent.mkdir(parents=True, exist_ok=True)
    test_link = test_parent / "test"
    test_link.symlink_to(shared / "test", target_is_directory=True)

    checkpoint_hash = hashlib.sha256(
        (work / "original.pth").read_bytes()
    ).hexdigest()
    (work / "checkpoint_sha256.txt").write_text(
        checkpoint_hash + "\n",
        encoding="utf-8",
    )

    if method != "ADDFL":
        raise NotImplementedError(
            "This configured runner is intended for ADDFL-only experiments. "
            "Use --methods ADDFL."
        )

    command = build_addfl_command(
        work=work,
        shared=shared,
        data_dir=data_dir,
        model=model,
        seed=seed,
        reference_per_class=args.reference_per_class,
        proxy_per_class=args.proxy_per_class,
    )

    ranking = work / "results" / "noManual_sorted_score_list.json"
    stage_path = work / "results" / "phase1_time.json"

    run_config = {
        "noise": noise,
        "model": model,
        "seed": seed,
        "method": method,
        "epochs": args.epochs,
        "reference_per_class": args.reference_per_class,
        "expected_reference_total": 10 * args.reference_per_class,
        "proxy_per_class": args.proxy_per_class,
        "expected_proxy_total": 10 * args.proxy_per_class,
        "base_checkpoint_sha256": checkpoint_hash,
        "train_data_source": str(source_train),
        "test_data_source": str(shared / "test"),
    }
    write_json(work / "run_config.json", run_config)
    write_json(work / "command.json", {"argv": command})

    print("\n" + "=" * 78, flush=True)
    print(
        f"[ADDFL START] noise={noise} | model={model} | seed={seed} | "
        f"reference={args.reference_per_class}/class | "
        f"proxy={args.proxy_per_class}/class",
        flush=True,
    )
    print("=" * 78, flush=True)

    return_code, elapsed = execute(
        command,
        work,
        work / "run.log",
        seed,
    )

    row = {
        "noise": noise,
        "model": model,
        "seed": seed,
        "method": method,
        "status": "failed",
        "wall_s": elapsed,
        "pipeline_s": "",
        "train_s": train_info["seconds"],
        "PoBL10": "",
        "PoBL20": "",
        "PoBL50": "",
        "RAUC": "",
        "APFD": "",
        "ROC_AUC": "",
        "error": "",
    }

    try:
        if return_code != 0:
            raise RuntimeError(f"ADDFL process exited with code {return_code}")

        if not stage_path.is_file():
            raise FileNotFoundError(f"ADDFL timing file missing: {stage_path}")
        if not ranking.is_file():
            raise FileNotFoundError(f"ADDFL ranking file missing: {ranking}")

        timing = json.loads(stage_path.read_text(encoding="utf-8"))

        if "total_s" not in timing:
            raise KeyError(f"'total_s' missing from {stage_path}")

        if timing.get("model_cache_reused", False):
            raise RuntimeError("ADDFL reused an adversarial-model cache.")
        if not timing.get("adversarial_training_performed", False):
            raise RuntimeError("ADDFL adversarial training was not performed.")

        metrics = evaluate(shared / "truth.json", ranking)

        required_metrics = (
            "PoBL10",
            "PoBL20",
            "PoBL50",
            "RAUC",
            "APFD",
            "ROC_AUC",
        )
        missing_metrics = [k for k in required_metrics if k not in metrics]
        if missing_metrics:
            raise RuntimeError(
                "evaluate() did not return required metrics: "
                + ", ".join(missing_metrics)
                + ". Check evaluate.py."
            )

        row["pipeline_s"] = timing["total_s"]
        row.update(metrics)
        row["status"] = "ok"

        # Audit the actual reference indices saved by ADDFL.
        # CIFAR-10 has 10 classes; each must contribute exactly K references.
        reference_path = work / "results" / "random_index.json"
        labels_path = work / "results" / "gt_list.json"
        if not reference_path.is_file() or not labels_path.is_file():
            raise FileNotFoundError(
                "ADDFL reference audit files are missing: "
                "random_index.json and/or gt_list.json"
            )

        reference_indices = json.loads(
            reference_path.read_text(encoding="utf-8")
        )
        feature_labels = json.loads(
            labels_path.read_text(encoding="utf-8")
        )

        expected_count = 10 * args.reference_per_class
        if len(reference_indices) != expected_count:
            raise RuntimeError(
                f"Expected {expected_count} reference indices, "
                f"found {len(reference_indices)}."
            )
        if len(set(reference_indices)) != len(reference_indices):
            raise RuntimeError("Duplicate reference indices detected.")

        if any(
            int(i) < 0 or int(i) >= len(feature_labels)
            for i in reference_indices
        ):
            raise RuntimeError("Reference index is outside feature-label range.")

        class_counts = [0] * 10
        for index in reference_indices:
            label = int(feature_labels[int(index)])
            if not 0 <= label < 10:
                raise RuntimeError(f"Invalid reference class label: {label}")
            class_counts[label] += 1

        if class_counts != [args.reference_per_class] * 10:
            raise RuntimeError(
                f"Reference class counts are incorrect: {class_counts}"
            )

        print(
            f"[REFERENCE AUDIT] total={len(reference_indices)}, "
            f"per_class={class_counts}",
            flush=True,
        )

    except Exception as exc:
        row["status"] = "failed"
        row["error"] = repr(exc)

    write_json(work / "result.json", row)
    record_result(out_dir, row)

    print("\n[ADDFL RESULT]", json.dumps(row, indent=2, ensure_ascii=False), flush=True)
    return row["status"] == "ok"


def main():
    args = parse_args()

    # This script may run other methods only if explicitly requested, but
    # the current ADDFL experiment should be launched with --methods ADDFL.
    if args.methods != ["ADDFL"]:
        raise SystemExit(
            "This revised script is configured for ADDFL-only runs. "
            "Please use --methods ADDFL."
        )

    if not args.prepare_only and any(m != "ADDFL" for m in args.methods):
        raise SystemExit("Only ADDFL is enabled in this runner.")

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_path = Path(args.labels).resolve()
    if not labels_path.is_file():
        raise FileNotFoundError(f"CIFAR-10N labels file not found: {labels_path}")

    label_hash = hashlib.sha256(labels_path.read_bytes()).hexdigest()

    failed = False
    total_runs = (
        len(args.noises) * len(args.models) * len(args.seeds)
    )
    run_index = 0

    print("=" * 78)
    print("[EXPERIMENT CONFIG]")
    print(f"Output: {out_dir}")
    print(f"Noises: {args.noises}")
    print(f"Models: {args.models}")
    print(f"Seeds: {args.seeds}")
    print(f"Methods: {args.methods}")
    print(f"Epochs: {args.epochs}")
    print(f"References per class: {args.reference_per_class}")
    print(f"Proxies per class: {args.proxy_per_class}")
    print(f"Total ADDFL runs: {total_runs}")
    print("=" * 78, flush=True)

    for noise in args.noises:
        for model in args.models:
            for seed in args.seeds:
                run_index += 1
                print(
                    f"\n[EXPERIMENT {run_index}/{total_runs}] "
                    f"{noise} | {model} | seed={seed}",
                    flush=True,
                )

                case_dir, shared, train_info = prepare_shared(
                    noise=noise,
                    model=model,
                    seed=seed,
                    args=args,
                    out_dir=out_dir,
                    labels_path=labels_path,
                    label_hash=label_hash,
                )

                if args.prepare_only:
                    print(f"[PREPARE ONLY] Finished: {shared}", flush=True)
                    continue

                ok = run_one_method(
                    noise=noise,
                    model=model,
                    seed=seed,
                    method="ADDFL",
                    args=args,
                    out_dir=out_dir,
                    case_dir=case_dir,
                    shared=shared,
                    train_info=train_info,
                )
                if not ok:
                    failed = True
                    print(
                        f"[WARNING] ADDFL failed for {noise}; "
                        "continuing to the next noise setting.",
                        flush=True,
                    )

    summary_path = out_dir / "summary.csv"
    print("\n" + "=" * 78)
    print(f"[ALL RUNS FINISHED] summary={summary_path}")
    print("=" * 78, flush=True)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
