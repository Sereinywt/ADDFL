#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build an independent diagnostic pool: clean easy/hard, clean errors, label faults, input faults."""
import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image

ADDON_DIR = Path(__file__).resolve().parents[1]
ROOT = ADDON_DIR.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ADDON_DIR))
from adversarial_phase1_rebuttal import AdversarialPhase1, build_data_s_from_folder, default_paths, safe_torch_load, dataset  # noqa


def make_engine_args(args):
    ns = SimpleNamespace(
        data_root=args.data_root,
        dataset_name=args.dataset_name,
        noise_type=args.noise_type,
        model_name=args.model_name,
        class_path=args.class_path,
        model_args=args.model_args,
        model_clean_path=args.model_clean_path,
        train_clean_root=args.train_clean_root,
        train_noisy_root=args.train_noisy_root,
        test_root=args.test_root,
        feature_root=None,
        image_size=args.image_size,
        output_dir=str(Path(args.out_dir) / "_builder_tmp"),
        model_cache_dir=str(Path(args.out_dir) / "_builder_tmp" / "models"),
        seed=args.seed,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        adv_epochs=1,
        adv_lr=0.001,
        attack_steps=1,
        pgd_epsilon=0.03,
        pgd_alpha=0.007,
        proxy_type="uniform",
        proxy_per_class=1,
        reuse_model_cache=False,
        allow_partial_checkpoint=args.allow_partial_checkpoint,
    )
    default_paths(ns)
    return ns


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=os.environ.get("ADDFL_DATA_ROOT", str(ROOT / "dataset")))
    p.add_argument("--dataset_name", required=True, choices=["KMNIST", "CIFAR10", "MNIST", "EMNIST"])
    p.add_argument("--noise_type", required=True,
                   choices=["RandomLabelNoise", "RandomDataNoise", "SpecificLabelNoise", "SpecificDataNoise"])
    p.add_argument("--model_name", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--class_path", default=None)
    p.add_argument("--model_args", default=None)
    p.add_argument("--model_clean_path", default=None)
    p.add_argument("--train_clean_root", default=None)
    p.add_argument("--train_noisy_root", default=None)
    p.add_argument("--test_root", default=None)
    p.add_argument("--image_size", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_per_class", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--gaussian_sigma", type=float, default=0.18,
                   help="Input corruption standard deviation in raw pixel [0,1] space.")
    p.add_argument("--allow_partial_checkpoint", action="store_true")
    args = p.parse_args()
    if args.n_per_class < 1:
        raise ValueError("n_per_class must be >= 1")

    engine_args = make_engine_args(args)
    engine = AdversarialPhase1(engine_args)
    test_root = engine_args.test_root
    if not os.path.isdir(test_root):
        raise FileNotFoundError(f"Clean test root not found: {test_root}")

    data_s = build_data_s_from_folder(test_root, engine_args.class_path)
    test_ds = dataset(
        root=test_root,
        classes_path=engine_args.class_path,
        transform=engine.transform,
        image_size=engine.image_size,
        image_set="",
        data_s=data_s,
    )
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(engine.device.type == "cuda"))

    model = engine._load_clean_model()
    samples = []
    model.eval()
    with torch.no_grad():
        for images, labels, relpaths in loader:
            images = images.to(engine.device)
            labels = labels.to(engine.device).long()
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            losses = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
            preds = probs.argmax(dim=1)
            confs = probs.max(dim=1).values
            for i in range(len(labels)):
                rel = relpaths[i] if isinstance(relpaths, (tuple, list)) else relpaths
                samples.append({
                    "relpath": str(rel).replace("\\", "/"),
                    "true_label": int(labels[i].item()),
                    "pred": int(preds[i].item()),
                    "loss": float(losses[i].item()),
                    "confidence": float(confs[i].item()),
                    "correct": bool(preds[i].item() == labels[i].item()),
                })

    class_names = engine.class_names
    id_to_name = {int(v): k for k, v in engine.class_map.items()}
    by_class = {c: [] for c in range(engine.class_num)}
    for item in samples:
        by_class[item["true_label"]].append(item)

    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    for cname in class_names:
        (out_dir / cname).mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    manifest = []
    group_counts = {}

    def copy_record(item, group, observed_label, corrupt=False):
        true_label = item["true_label"]
        observed_name = id_to_name[int(observed_label)]
        src = Path(test_root) / item["relpath"]
        if not src.is_file():
            raise FileNotFoundError(f"Source image missing: {src}")
        out_name = f"{group.lower().replace('-', '_')}__true{true_label}__{len(manifest):07d}.png"
        dst_rel = f"{observed_name}/{out_name}"
        dst = out_dir / dst_rel
        with Image.open(src) as im:
            mode = "L" if int(engine.image_size[2]) == 1 else "RGB"
            im = im.convert(mode)
            if corrupt:
                arr = np.asarray(im).astype(np.float32) / 255.0
                noise = np_rng.normal(0.0, args.gaussian_sigma, size=arr.shape)
                arr = np.clip(arr + noise, 0.0, 1.0)
                im = Image.fromarray((arr * 255.0).round().astype(np.uint8), mode=mode)
            im.save(dst, format="PNG")
        manifest.append({
            "relative_path": dst_rel,
            "group": group,
            "is_fault": int(group in ("Label-Fault", "Input-Fault")),
            "true_label": int(true_label),
            "observed_label": int(observed_label),
            "source_relative_path": item["relpath"],
            "clean_model_prediction": int(item["pred"]),
            "clean_model_loss": float(item["loss"]),
            "clean_model_confidence": float(item["confidence"]),
        })
        group_counts[group] = group_counts.get(group, 0) + 1

    for cls in range(engine.class_num):
        items = by_class[cls]
        correct = sorted([x for x in items if x["correct"]], key=lambda z: z["loss"])
        wrong = sorted([x for x in items if not x["correct"]], key=lambda z: z["loss"], reverse=True)
        # Clean-Easy/Clean-Hard are defined only among correctly classified images.
        # If a class has too few correct predictions, keep the pool buildable and
        # report the reduced/absent clean groups rather than silently relabeling errors.
        n = min(args.n_per_class, len(correct) // 2) if len(correct) >= 2 else 0
        if n > 0:
            easy = correct[:n]
            hard = correct[-n:]
            for item in easy:
                copy_record(item, "Clean-Easy", cls, corrupt=False)
            for item in hard:
                copy_record(item, "Clean-Hard", cls, corrupt=False)
        else:
            print(f"[WARN] class={cls}: fewer than two correctly classified samples; Clean-Easy/Hard omitted for this class.")

        for item in wrong[:args.n_per_class]:
            copy_record(item, "Clean-Misclassified", cls, corrupt=False)

        # Real image, deliberately incorrect observed label. Prefer correctly
        # classified source images; if none exist, fall back to clean test images.
        label_candidates = correct[n:min(len(correct), 2 * n)] if n > 0 else []
        label_candidates = label_candidates or correct or items
        chosen = rng.sample(label_candidates, k=min(args.n_per_class, len(label_candidates)))
        wrong_label = (cls + 1) % engine.class_num
        for item in chosen:
            copy_record(item, "Label-Fault", wrong_label, corrupt=False)

        # Corrupted input while preserving the original class label.
        input_candidates = (correct[-min(args.n_per_class, len(correct)):] if correct else items[:args.n_per_class])
        for item in input_candidates:
            copy_record(item, "Input-Fault", cls, corrupt=True)

    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    metadata = {
        "dataset_name": args.dataset_name,
        "model_name": args.model_name,
        "seed": args.seed,
        "source_test_root": os.path.abspath(test_root),
        "n_per_class_requested": args.n_per_class,
        "gaussian_sigma": args.gaussian_sigma,
        "num_samples": len(manifest),
        "group_counts": group_counts,
        "class_map": engine.class_map,
        "note": "The pool is built from clean test images. Label-Fault changes only the folder/observed label; Input-Fault adds Gaussian pixel noise.",
    }
    with open(out_dir / "pool_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f"[DONE] Diagnostic pool: {out_dir}")


if __name__ == "__main__":
    main()
