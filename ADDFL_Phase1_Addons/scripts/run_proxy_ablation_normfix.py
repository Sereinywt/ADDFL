#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run proxy ablations using the already validated normalized KMNIST model cache."""
import argparse, os, subprocess, sys
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1]
PROJECT = ADDON.parent
ENTRY = ADDON / "adversarial_phase1_rebuttal.py"
EVAL = ADDON / "scripts" / "evaluate_fault_ranking.py"
SUMMARY = ADDON / "scripts" / "summarize_proxy_ablation.py"

def run(cmd):
    print("\n[RUN]", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), cwd=PROJECT, check=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--normalized_model_args", required=True)
    p.add_argument("--model_cache_dir", required=True,
                   help="Existing normalized run's model_cache; its model_adv.pth will be reused.")
    p.add_argument("--output_root", default=str(PROJECT / "phase1_outputs_normfix" / "proxy_ablation"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--proxy_types", default="uniform,gaussian,real_flip,proxy_free")
    p.add_argument("--proxy_counts", default="1,5,10")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--attack_steps", type=int, default=7)
    a = p.parse_args()

    data = Path(a.data_root).resolve()
    args_file = Path(a.normalized_model_args).resolve()
    cache = Path(a.model_cache_dir).resolve()
    fault_json = data / "RandomLabelNoise" / "KMNIST" / "train" / "name2isfault.json"
    adv_ckpt = cache / "model_adv.pth"
    clean_ckpt = data / "OriginalTrainData" / "KMNIST" / "LeNet5.pth"
    for q in [args_file, fault_json, adv_ckpt, clean_ckpt]:
        if not q.is_file():
            raise FileNotFoundError(q)

    base = Path(a.output_root).resolve() / "KMNIST" / "RandomLabelNoise" / "LeNet5" / f"seed_{a.seed}"
    base.mkdir(parents=True, exist_ok=True)
    proxy_types = [x.strip() for x in a.proxy_types.split(",") if x.strip()]
    counts = [int(x.strip()) for x in a.proxy_counts.split(",") if x.strip()]

    for proxy in proxy_types:
        use_counts = [1] if proxy == "proxy_free" else counts
        for count in use_counts:
            out = base / f"{proxy}_n{count}"
            cmd = [
                sys.executable, ENTRY,
                "--data_root", data,
                "--dataset_name", "KMNIST",
                "--noise_type", "RandomLabelNoise",
                "--model_name", "LeNet5",
                "--model_args", args_file,
                "--model_clean_path", clean_ckpt,
                "--seed", str(a.seed),
                "--image_size", "(28, 28, 1)",
                "--proxy_type", proxy,
                "--proxy_per_class", str(count),
                "--output_dir", out,
                "--model_cache_dir", cache,
                "--batch_size", str(a.batch_size),
                "--num_workers", str(a.num_workers),
                "--attack_steps", str(a.attack_steps),
                "--device", a.device,
                "--reuse_model_cache",
            ]
            run(cmd)
            run([
                sys.executable, EVAL,
                "--run_dir", out,
                "--name2isfault", fault_json,
            ])

    run([
        sys.executable, SUMMARY,
        "--base_dir", base,
        "--output_csv", base / "proxy_ablation_summary.csv",
    ])
    print("\n[DONE] Proxy ablation summary:", base / "proxy_ablation_summary.csv")

if __name__ == "__main__":
    main()
