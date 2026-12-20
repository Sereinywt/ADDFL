#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate the cached Clean/Adv KMNIST models using the corrected normalized transform."""
import argparse
import json
import os
import sys
from pathlib import Path

# When this file is executed as scripts/<name>.py, Python places only the
# scripts directory on sys.path. Add the add-on root so the sibling main
# module adversarial_phase1_rebuttal.py can be imported reliably.
ADDON_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ADDON_ROOT not in sys.path:
    sys.path.insert(0, ADDON_ROOT)

import torch
from torch.utils.data import DataLoader

from adversarial_phase1_rebuttal import (
    make_parser, default_paths, AdversarialPhase1,
    dataset, build_data_s_from_folder, safe_torch_load,
)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--normalized_model_args", required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()

    run_dir = Path(a.run_dir).resolve()
    cache_dir = run_dir / "model_cache"
    adv_path = cache_dir / "model_adv.pth"
    if not adv_path.is_file():
        raise FileNotFoundError(f"Adv checkpoint not found: {adv_path}")

    args = make_parser().parse_args([
        "--data_root", a.data_root,
        "--dataset_name", "KMNIST",
        "--noise_type", "RandomLabelNoise",
        "--model_name", "LeNet5",
        "--model_args", a.normalized_model_args,
        "--output_dir", str(run_dir),
        "--model_cache_dir", str(cache_dir),
        "--image_size", "(28, 28, 1)",
        "--device", a.device,
        "--batch_size", str(a.batch_size),
        "--num_workers", str(a.num_workers),
    ])
    default_paths(args)
    engine = AdversarialPhase1(args)

    model_clean = engine._load_clean_model()
    model_adv = engine._build_model()
    state = safe_torch_load(str(adv_path), map_location=engine.device)
    model_adv.load_state_dict(engine._extract_state_dict(state), strict=True)
    model_clean.eval()
    model_adv.eval()

    results = {}
    for split, root in [
        ("clean_train", args.train_clean_root),
        ("clean_test", args.test_root),
    ]:
        data_s = build_data_s_from_folder(root, args.class_path)
        ds = dataset(
            root=root,
            classes_path=args.class_path,
            transform=engine.transform,
            image_size=engine.image_size,
            image_set="",
            data_s=data_s,
        )
        loader = DataLoader(
            ds, batch_size=a.batch_size, shuffle=False,
            num_workers=a.num_workers,
            pin_memory=(engine.device.type == "cuda"),
        )

        total = clean_correct = adv_correct = disagreement = 0
        prob_l2_sum = 0.0
        with torch.no_grad():
            for images, labels, _ in loader:
                images = images.to(engine.device)
                labels = labels.to(engine.device).long()
                clean_logits = model_clean(images)
                adv_logits = model_adv(images)
                clean_prob = torch.softmax(clean_logits, dim=1)
                adv_prob = torch.softmax(adv_logits, dim=1)
                clean_pred = clean_logits.argmax(dim=1)
                adv_pred = adv_logits.argmax(dim=1)

                n = labels.numel()
                total += n
                clean_correct += (clean_pred == labels).sum().item()
                adv_correct += (adv_pred == labels).sum().item()
                disagreement += (clean_pred != adv_pred).sum().item()
                prob_l2_sum += torch.linalg.vector_norm(
                    clean_prob - adv_prob, ord=2, dim=1
                ).sum().item()

        results[split] = {
            "num_samples": total,
            "clean_accuracy": clean_correct / total,
            "adv_accuracy": adv_correct / total,
            "prediction_disagreement_rate": disagreement / total,
            "mean_probability_l2": prob_l2_sum / total,
        }

    out_path = run_dir / "model_quality_normalized.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(json.dumps(results, indent=2, ensure_ascii=False))
    print("[SAVED]", out_path)

if __name__ == "__main__":
    main()
