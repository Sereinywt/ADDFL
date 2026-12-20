#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the Phase-1 synthetic-proxy ablations with isolated outputs."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ADDON_DIR = Path(__file__).resolve().parents[1]
ROOT = ADDON_DIR.parent
ENTRY = ADDON_DIR / "adversarial_phase1_rebuttal.py"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=os.environ.get("ADDFL_DATA_ROOT", str(ROOT / "dataset")))
    p.add_argument("--dataset_name", required=True, choices=["KMNIST", "CIFAR10", "MNIST", "EMNIST"])
    p.add_argument("--noise_type", required=True,
                   choices=["RandomLabelNoise", "RandomDataNoise", "SpecificLabelNoise", "SpecificDataNoise"])
    p.add_argument("--model_name", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--proxy_types", default="uniform,gaussian,real_flip,proxy_free")
    p.add_argument("--proxy_counts", default="1,5,10")
    p.add_argument("--output_root", default=str(ROOT / "phase1_outputs" / "proxy_ablation"))
    p.add_argument("--name2isfault", default=None)
    p.add_argument("--feature_root", default=None)
    p.add_argument("--class_path", default=None)
    p.add_argument("--model_args", default=None)
    p.add_argument("--model_clean_path", default=None)
    p.add_argument("--train_clean_root", default=None)
    p.add_argument("--train_noisy_root", default=None)
    p.add_argument("--test_root", default=None)
    p.add_argument("--proxy_real_root", default=None)
    p.add_argument("--image_size", default=None)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--adv_epochs", type=int, default=1)
    p.add_argument("--attack_steps", type=int, default=7)
    p.add_argument("--device", default="auto")
    p.add_argument("--allow_partial_checkpoint", action="store_true")
    args = p.parse_args()

    proxy_types = [x.strip() for x in args.proxy_types.split(",") if x.strip()]
    proxy_counts = [int(x.strip()) for x in args.proxy_counts.split(",") if x.strip()]
    valid = {"uniform", "gaussian", "real_flip", "proxy_free"}
    bad = set(proxy_types) - valid
    if bad:
        raise ValueError(f"Unknown proxy types: {sorted(bad)}")

    base = Path(args.output_root) / args.dataset_name / args.noise_type / args.model_name / f"seed_{args.seed}"
    shared_model_cache = base / "shared_model_cache"
    shared_model_cache.mkdir(parents=True, exist_ok=True)
    first_run = True

    for proxy_type in proxy_types:
        counts = [1] if proxy_type == "proxy_free" else proxy_counts
        for count in counts:
            out_dir = base / f"{proxy_type}_n{count}"
            cmd = [
                sys.executable, str(ENTRY),
                "--data_root", args.data_root,
                "--dataset_name", args.dataset_name,
                "--noise_type", args.noise_type,
                "--model_name", args.model_name,
                "--seed", str(args.seed),
                "--proxy_type", proxy_type,
                "--proxy_per_class", str(count),
                "--output_dir", str(out_dir),
                "--model_cache_dir", str(shared_model_cache),
                "--batch_size", str(args.batch_size),
                "--num_workers", str(args.num_workers),
                "--adv_epochs", str(args.adv_epochs),
                "--attack_steps", str(args.attack_steps),
                "--device", args.device,
            ]
            optional = {
                "--feature_root": args.feature_root,
                "--class_path": args.class_path,
                "--model_args": args.model_args,
                "--model_clean_path": args.model_clean_path,
                "--train_clean_root": args.train_clean_root,
                "--train_noisy_root": args.train_noisy_root,
                "--test_root": args.test_root,
                "--proxy_real_root": args.proxy_real_root,
                "--image_size": args.image_size,
            }
            for key, value in optional.items():
                if value:
                    cmd.extend([key, value])
            if args.allow_partial_checkpoint:
                cmd.append("--allow_partial_checkpoint")
            if not first_run:
                cmd.append("--reuse_model_cache")

            print("\n[RUN]", " ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
            first_run = False


    name2fault = args.name2isfault or str(
        Path(args.data_root) / args.noise_type / args.dataset_name / "train" / "name2isfault.json"
    )
    evaluator = ADDON_DIR / "scripts" / "evaluate_fault_ranking.py"
    for variant_dir in sorted(base.iterdir()):
        if variant_dir.is_dir() and (variant_dir / "noManual_sorted_score_list.json").is_file():
            cmd = [sys.executable, str(evaluator),
                   "--run_dir", str(variant_dir),
                   "--name2isfault", name2fault]
            subprocess.run(cmd, cwd=ROOT, check=True)
    summarizer = ADDON_DIR / "scripts" / "summarize_proxy_ablation.py"
    subprocess.run([
        sys.executable, str(summarizer),
        "--base_dir", str(base),
        "--output_csv", str(base / "proxy_ablation_summary.csv")
    ], cwd=ROOT, check=True)
    print(f"\\n[FINISHED] Proxy ablation outputs: {base}")



if __name__ == "__main__":
    main()
