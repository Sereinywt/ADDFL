#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

import argparse
import csv
import json

from src.common import (
    load_config,
    load_json,
    resolve_dataset_paths,
    build_model,
    load_checkpoint,
    resolve_clean_checkpoint,
    resolve_adv_checkpoint,
    load_transform,
    FolderImageDataset,
    make_loader,
    save_json,
    set_seed,
    get_input_size,
)
from src.feature_engine import extract_features, extract_proxy_features
from src.pipeline import fit_detector
from src.diagnostics import (
    build_diagnostic_pool,
    score_diagnostic_pool,
    summarize_diagnostic,
)


import pathlib

def main():
    ap = argparse.ArgumentParser(
        description="Matched five-group hard-sample/fault diagnostic on a held-out clean test pool."
    )
    ap.add_argument("--config", default="config/revision_config.json")
    ap.add_argument("--dataset", default="KMNIST")
    ap.add_argument("--model", default="LeNet5")
    ap.add_argument("--noise", default="RandomLabelNoise")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--distribution", choices=["uniform", "gaussian"], default="uniform")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument(
        "--per-class",
        type=int,
        default=0,
        help="0 uses all clean-model misclassified test samples per class; positive values cap the number per class.",
    )
    ap.add_argument("--input-noise-std", type=float, default=0.18)
    ap.add_argument("--feature-mode", choices=["full", "probability", "loss", "discrepancy"], default="full")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--tag", default="fullpool_v2")
    ap.add_argument("--adv-checkpoint")
    ap.add_argument("--clean-checkpoint")
    a = ap.parse_args()

    if a.per_class < 0:
        raise ValueError("--per-class must be >= 0; use 0 for all available misclassified samples.")
    if a.input_noise_std < 0:
        raise ValueError("--input-noise-std must be non-negative.")

    cfg = load_config(a.config)
    set_seed(a.seed)
    paths = resolve_dataset_paths(cfg, a.dataset, a.noise)
    class_map = load_json(paths["class_path"])
    num_classes = len(class_map)

    device = cfg.get("device", "cuda:0")
    if str(device).startswith("cuda") and not __import__("torch").cuda.is_available():
        device = "cpu"

    clean_ckpt = a.clean_checkpoint or resolve_clean_checkpoint(cfg, a.dataset, a.model)
    adv_ckpt = a.adv_checkpoint or resolve_adv_checkpoint(cfg, a.noise, a.dataset, a.model)
    if not clean_ckpt or not adv_ckpt:
        raise FileNotFoundError("Need both Clean and Adv checkpoints. Check the retrained KMNIST configuration.")

    model_orig = build_model(cfg, a.dataset, a.model, num_classes)
    model_adv = build_model(cfg, a.dataset, a.model, num_classes)
    clean_load = load_checkpoint(model_orig, clean_ckpt, strict=True)
    adv_load = load_checkpoint(model_adv, adv_ckpt, strict=True)
    model_orig.to(device).eval()
    model_adv.to(device).eval()

    transform, transform_source = load_transform(cfg, a.dataset)
    input_size = get_input_size(cfg, a.dataset, a.model)

    # Reproduce the ADDFL detector construction used by the main pipeline.
    train_ds = FolderImageDataset(paths["noisy_root"], class_map, transform, input_size)
    train_loader = make_loader(
        train_ds,
        cfg.get("batch_size", 128),
        cfg.get("num_workers", 4),
        shuffle=False,
    )
    real = extract_features(model_orig, model_adv, train_loader, num_classes, device, "diagnostic_detector_train")

    proxy_cfg = cfg.get("proxy", {})
    proxy, proxy_labels, proxy_time = extract_proxy_features(
        model_orig,
        model_adv,
        transform,
        input_size,
        num_classes,
        a.k,
        a.distribution,
        device,
        a.seed,
        batch_size=cfg.get("batch_size", 128),
        gaussian_mean=proxy_cfg.get("gaussian_mean", 0.5),
        gaussian_std=proxy_cfg.get("gaussian_std", 0.2),
    )
    detector, selected_indices, reference_indices = fit_detector(
        real["features"],
        real["labels"],
        proxy,
        num_classes,
        a.feature_mode,
        proxy_cfg.get("detector_C", 1.0),
        proxy_cfg.get("detector_max_iter", 1000),
        proxy_cfg.get("detector_class_weight", "balanced"),
    )

    groups = build_diagnostic_pool(
        paths["clean_test_root"],
        class_map,
        transform,
        input_size,
        model_orig,
        per_class=a.per_class,
        input_noise_std=a.input_noise_std,
        seed=a.seed,
        device=device,
    )
    group_metadata = groups.pop("_metadata")

    rows = score_diagnostic_pool(
        groups,
        model_orig,
        model_adv,
        transform,
        input_size,
        num_classes,
        detector,
        selected_indices,
        device,
        a.input_noise_std,
        a.seed,
    )
    summary = summarize_diagnostic(rows, seed=a.seed, bootstrap=a.bootstrap)

    out_dir = (
        pathlib.Path(cfg["output_root"])
        / "diagnostics"
        / a.dataset
        / a.model
        / a.noise
        / f"seed_{a.seed}"
        / a.tag
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(summary, out_dir / "diagnostic_summary.json")
    save_json(rows, out_dir / "diagnostic_scores.json")

    with open(out_dir / "diagnostic_scores.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    group_sizes = {name: len(items) for name, items in groups.items()}
    metadata = {
        "dataset": a.dataset,
        "model": a.model,
        "noise": a.noise,
        "seed": a.seed,
        "per_class_argument": a.per_class,
        "sampling_mode": group_metadata["per_class_mode"],
        "per_class_counts": group_metadata["per_class_counts"],
        "group_sizes": group_sizes,
        "n_total": int(len(rows)),
        "n_unique_source_images": group_metadata["n_unique_source_images"],
        "input_noise_std": a.input_noise_std,
        "proxy_distribution": a.distribution,
        "proxy_k": a.k,
        "proxy_generation_s": proxy_time,
        "feature_mode": a.feature_mode,
        "transform_source": transform_source,
        "clean_checkpoint": clean_ckpt,
        "adv_checkpoint": adv_ckpt,
        "clean_checkpoint_load": clean_load,
        "adv_checkpoint_load": adv_load,
        "reference_indices": reference_indices.tolist(),
        "selected_feature_indices": selected_indices.tolist(),
    }
    save_json(metadata, out_dir / "metadata.json")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("GROUP_SIZES:", json.dumps(group_sizes, ensure_ascii=False))
    print("OUTPUT:", out_dir)


if __name__ == "__main__":
    main()
