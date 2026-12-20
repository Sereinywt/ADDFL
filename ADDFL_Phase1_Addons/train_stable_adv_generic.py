#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stable ADDFL adversarial fine-tuning for LeNet5 / ResNet18.

This adapts the CIFAR-10 VGG-16 stable recipe:
  - clean teacher + copied adversarial student
  - confidence-weighted clean CE and adversarial CE
  - confidence-weighted teacher/student KL distillation
  - frozen BatchNorm affine parameters and running statistics
  - SGD(momentum=0.9, nesterov=True), layer-group learning rates
  - PGD epsilon=0.01, alpha=0.002, 3 steps
After stable fine-tuning, it automatically runs the normal ADDFL Phase-1
feature extraction + proxy construction + ranking using the saved Adv model.
"""

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

import adversarial_phase1_rebuttal as phase1


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def freeze_bn(module: nn.Module):
    """Keep BN running statistics and affine parameters fixed."""
    for layer in module.modules():
        if isinstance(layer, _BatchNorm):
            layer.eval()
            if layer.weight is not None:
                layer.weight.requires_grad_(False)
            if layer.bias is not None:
                layer.bias.requires_grad_(False)


def weighted_mean(values: torch.Tensor, weights: torch.Tensor):
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, dtype=torch.long, non_blocking=True)
        logits = model(images)
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.numel()
    return {
        "accuracy": 100.0 * correct / max(total, 1),
        "loss": loss_sum / max(total, 1),
        "samples": total,
    }


def split_parameter_groups(model, model_name):
    """
    Match the VGG recipe's two LR groups:
      LeNet5: feature = all except f7; classifier = f7
      ResNet18: feature = all except fc; classifier = fc
    """
    if model_name == "LeNet5":
        is_head = lambda name: name.startswith("f7.")
    elif model_name == "ResNet18":
        is_head = lambda name: name.startswith("fc.")
    else:
        raise ValueError(f"Unsupported model for this stable recipe: {model_name}")

    feature_params, classifier_params = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if is_head(name):
            classifier_params.append(parameter)
        else:
            feature_params.append(parameter)

    if not feature_params or not classifier_params:
        raise RuntimeError(
            f"Could not split {model_name} parameters into feature/head groups. "
            "Check the model parameter names."
        )
    return feature_params, classifier_params


def calculate_detection_metrics(sorted_pairs, train_noisy_root):
    """
    Evaluate the ranked training samples against train/name2isfault.json.
    The original noise generators store labels by basename, so this function
    maps each ranked relative path to its basename before metric calculation.
    """
    fault_path = Path(train_noisy_root) / "name2isfault.json"
    if not fault_path.is_file():
        print(f"[METRICS][WARN] Missing ground-truth file: {fault_path}")
        return None

    with fault_path.open("r", encoding="utf-8") as f:
        fault_map = json.load(f)

    ranked_paths = [str(item[0]).replace("\\", "/") for item in sorted_pairs]
    scores = [float(item[1]) for item in sorted_pairs]

    y_true = []
    missing = []
    for rel_path in ranked_paths:
        basename = Path(rel_path).name
        if basename in fault_map:
            y_true.append(int(fault_map[basename]))
        elif rel_path in fault_map:
            y_true.append(int(fault_map[rel_path]))
        else:
            missing.append(rel_path)
            y_true.append(0)

    if missing:
        raise KeyError(
            f"{len(missing)} ranked samples are absent from {fault_path}; "
            f"examples: {missing[:5]}"
        )

    n = len(y_true)
    fault_count = int(sum(y_true))
    if n == 0 or fault_count == 0 or fault_count == n:
        print(
            f"[METRICS][WARN] Cannot calculate ranking metrics reliably: "
            f"N={n}, faulty={fault_count}."
        )
        return None

    fault_positions = [i for i, value in enumerate(y_true) if value == 1]
    apfd = 1.0 - (sum(fault_positions) / (n * fault_count)) + (1.0 / (2.0 * n))

    def pobl_at(ratio):
        # Same index convention as the project's evaluation.py.
        found = sum(
            1 for i, value in enumerate(y_true)
            if i < ratio * n and value == 1
        )
        return found / fault_count

    best_order = sorted(range(n), key=lambda i: y_true[i], reverse=True)
    ra_y, best_y = [], []
    for percentage in range(101):
        ratio = percentage / 100.0
        ra_y.append(100.0 * pobl_at(ratio))
        checked = sum(1 for i in range(n) if i < ratio * n)
        best_found = sum(1 for i in best_order[:checked] if y_true[i] == 1)
        best_y.append(100.0 * best_found / fault_count)

    denominator = float(np.trapz(best_y, dx=1.0))
    rauc = float(np.trapz(ra_y, dx=1.0) / denominator) if denominator > 0 else float("nan")
    roc_auc = float(roc_auc_score(y_true, scores))

    return {
        "num_samples": n,
        "num_faulty": fault_count,
        "fault_ratio": fault_count / n,
        "APFD": float(apfd),
        "POBL@10%": float(pobl_at(0.10)),
        "POBL@20%": float(pobl_at(0.20)),
        "POBL@30%": float(pobl_at(0.30)),
        "RAUC": rauc,
        "ROC_AUC": roc_auc,
    }


def print_top_ranked(sorted_pairs, top_k=10):
    print(f"\n[TOP-{top_k}] Highest suspiciousness scores")
    for rank, (path, score) in enumerate(sorted_pairs[:top_k], start=1):
        print(f"  {rank:02d}. score={float(score):.6f}  {path}")


def main():
    parser = phase1.make_parser()
    parser.description = "Stable adversarial fine-tuning + complete ADDFL Phase-1"
    parser.add_argument("--stable_epochs", type=int, default=2)
    parser.add_argument("--feature_lr", type=float, default=5e-6)
    parser.add_argument("--classifier_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--alpha", type=float, default=0.002)
    parser.add_argument("--stable_attack_steps", type=int, default=3)
    parser.add_argument("--kd_weight", type=float, default=2.0)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    args = parser.parse_args()

    if args.model_name not in ("LeNet5", "ResNet18"):
        raise ValueError("This script supports LeNet5 and ResNet18 only.")
    if args.stable_epochs < 1 or args.stable_attack_steps < 1:
        raise ValueError("stable_epochs and stable_attack_steps must be >= 1.")

    phase1.default_paths(args)
    seed_everything(args.seed)
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    device = torch.device(
        args.device if args.device != "auto"
        else ("cuda:0" if torch.cuda.is_available() else "cpu")
    )

    print("\n" + "=" * 88)
    print("[STABLE ADDFL] dataset={} | noise={} | model={}".format(
        args.dataset_name, args.noise_type, args.model_name
    ))
    print("=" * 88)
    print(f"[PATH] data_root       = {args.data_root}")
    print(f"[PATH] class_path      = {args.class_path}")
    print(f"[PATH] model_args      = {args.model_args}")
    print(f"[PATH] clean_checkpoint= {args.model_clean_path}")
    print(f"[PATH] noisy_train     = {args.train_noisy_root}")
    print(f"[PATH] clean_test      = {args.test_root}")
    print(f"[PATH] output_dir      = {args.output_dir}")
    print(f"[DEVICE] {device}")
    print(
        f"[CONFIG] epochs={args.stable_epochs}, batch={args.batch_size}, "
        f"feature_lr={args.feature_lr:g}, classifier_lr={args.classifier_lr:g}, "
        f"wd={args.weight_decay:g}, PGD=({args.epsilon:g},{args.alpha:g},"
        f"{args.stable_attack_steps}), KD={args.kd_weight:g}, T={args.temperature:g}"
    )

    # Build the same model, transform, dataset and PGD implementation used by
    # the regular ADDFL Phase-1 runner.
    engine = phase1.AdversarialPhase1(args)

    # The project model zoo supports two grayscale ResNet18 stems:
    # 3x3/no-maxpool and 7x7/maxpool. Detect the exact stem from the clean
    # checkpoint so EMNIST is not accidentally instantiated with the KMNIST
    # variant (or vice versa).
    if args.model_name == "ResNet18" and args.dataset_name.upper() in ("EMNIST", "KMNIST", "MNIST"):
        checkpoint = phase1.safe_torch_load(args.model_clean_path, map_location="cpu")
        state = phase1.AdversarialPhase1._extract_state_dict(checkpoint)
        conv1_weight = state.get("conv1.weight")
        if conv1_weight is not None:
            kernel_size = int(conv1_weight.shape[-1])
            detected_stem = "imagenet" if kernel_size == 7 else "cifar" if kernel_size == 3 else None
            if detected_stem is None:
                raise RuntimeError(
                    f"Cannot infer ResNet18 stem from conv1.weight shape={tuple(conv1_weight.shape)}"
                )
            configured_stem = engine.modelargs.get("stem")
            if configured_stem is not None and configured_stem != detected_stem:
                print(
                    f"[MODEL][WARN] model_args stem={configured_stem!r} conflicts with "
                    f"checkpoint kernel={kernel_size}; using checkpoint-compatible "
                    f"stem={detected_stem!r}."
                )
            engine.modelargs["stem"] = detected_stem
            print(
                f"[MODEL] ResNet18 stem auto-detected from checkpoint: "
                f"{detected_stem} (conv1 kernel={kernel_size}x{kernel_size})"
            )
        else:
            print(
                "[MODEL][WARN] conv1.weight was not found in the checkpoint; "
                "using the stem configured in model_args/model defaults."
            )

    teacher = engine._load_clean_model().to(device)
    # A strict checkpoint load plus a dummy forward pass verifies the model,
    # class count and configured input size before any expensive PGD training.
    with torch.no_grad():
        dummy = torch.zeros(
            1, int(engine.image_size[2]), int(engine.image_size[0]), int(engine.image_size[1]),
            device=device,
        )
        dummy_logits = teacher(dummy)
        if dummy_logits.ndim != 2 or dummy_logits.shape[1] != engine.class_num:
            raise RuntimeError(
                f"Model output shape {tuple(dummy_logits.shape)} does not match "
                f"the dataset class count ({engine.class_num})."
            )
    print(
        f"[MODEL CHECK] classes={engine.class_num}, image_size={tuple(engine.image_size)}, "
        f"logits_shape={tuple(dummy_logits.shape)}"
    )
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    student = copy.deepcopy(teacher).to(device)
    for parameter in student.parameters():
        parameter.requires_grad_(True)
    freeze_bn(student)

    feature_params, classifier_params = split_parameter_groups(
        student, args.model_name
    )
    optimizer = torch.optim.SGD(
        [
            {"params": feature_params, "lr": args.feature_lr},
            {"params": classifier_params, "lr": args.classifier_lr},
        ],
        momentum=0.9,
        weight_decay=args.weight_decay,
        nesterov=True,
    )

    # Noisy training set.
    train_data_s = phase1.build_data_s_from_folder(
        args.train_noisy_root, args.class_path
    )
    train_ds = phase1.dataset(
        root=args.train_noisy_root,
        classes_path=args.class_path,
        transform=engine.transform,
        image_size=engine.image_size,
        image_set="",
        data_s=train_data_s,
    )
    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        generator=train_generator,
        persistent_workers=(args.num_workers > 0),
    )

    # Clean test set is for reporting only; it is never used for checkpoint
    # selection or optimization.
    test_data_s = phase1.build_data_s_from_folder(
        args.test_root, args.class_path
    )
    test_ds = phase1.dataset(
        root=args.test_root,
        classes_path=args.class_path,
        transform=engine.transform,
        image_size=engine.image_size,
        image_set="",
        data_s=test_data_s,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    clean_metrics = evaluate(teacher, test_loader, device)
    print(f"[TEACHER] clean_test_acc={clean_metrics['accuracy']:.2f}% "
          f"loss={clean_metrics['loss']:.5f}")

    temperature = float(args.temperature)
    start_train = time.time()
    final_metrics = None

    for epoch in range(args.stable_epochs):
        student.train()
        freeze_bn(student)

        total_loss = total_clean_ce = total_adv_ce = total_kd = 0.0
        total_seen = 0

        for step, (images, labels, _) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, dtype=torch.long, non_blocking=True)

            # Clean teacher confidence in the observed (possibly corrupted) label.
            with torch.no_grad():
                teacher_logits = teacher(images)
                teacher_probs = torch.softmax(teacher_logits, dim=1)
                observed_conf = teacher_probs.gather(
                    1, labels.view(-1, 1)
                ).squeeze(1)
                weights = observed_conf.square()
                weights = weights / weights.mean().clamp_min(1e-8)
                weights = weights.clamp(min=0.05, max=2.0)

            # Clean-view student prediction.
            freeze_bn(student)
            logits_clean = student(images)

            # PGD is constrained in raw [0,1] pixel units by the Phase-1 engine.
            adv_images = engine.pgd_attack(
                student,
                images,
                labels,
                epsilon=args.epsilon,
                alpha=args.alpha,
                iters=args.stable_attack_steps,
            )
            freeze_bn(student)
            logits_adv = student(adv_images)

            ce_clean_each = F.cross_entropy(
                logits_clean, labels, reduction="none"
            )
            ce_adv_each = F.cross_entropy(
                logits_adv, labels, reduction="none"
            )
            ce_clean = weighted_mean(ce_clean_each, weights)
            ce_adv = weighted_mean(ce_adv_each, weights)

            kd_each = F.kl_div(
                F.log_softmax(logits_clean / temperature, dim=1),
                F.softmax(teacher_logits / temperature, dim=1),
                reduction="none",
            ).sum(dim=1) * (temperature * temperature)
            kd = weighted_mean(kd_each, weights)

            loss = 0.25 * ce_clean + 0.75 * ce_adv + args.kd_weight * kd

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in student.parameters() if p.requires_grad],
                max_norm=args.grad_clip,
            )
            optimizer.step()

            batch_size = labels.size(0)
            total_seen += batch_size
            total_loss += float(loss.detach()) * batch_size
            total_clean_ce += float(ce_clean.detach()) * batch_size
            total_adv_ce += float(ce_adv.detach()) * batch_size
            total_kd += float(kd.detach()) * batch_size

            if step % 100 == 0 or step == len(train_loader):
                print(
                    f"[TRAIN] epoch={epoch+1}/{args.stable_epochs} "
                    f"step={step}/{len(train_loader)} "
                    f"loss={float(loss.detach()):.5f} "
                    f"cleanCE={float(ce_clean.detach()):.5f} "
                    f"advCE={float(ce_adv.detach()):.5f} "
                    f"KD={float(kd.detach()):.5f}"
                )

        print(
            f"[EPOCH {epoch+1}] mean_loss={total_loss/max(total_seen,1):.6f} "
            f"cleanCE={total_clean_ce/max(total_seen,1):.6f} "
            f"advCE={total_adv_ce/max(total_seen,1):.6f} "
            f"KD={total_kd/max(total_seen,1):.6f}"
        )

        final_metrics = evaluate(student, test_loader, device)
        print(
            f"[TEST REPORT] epoch={epoch+1}/{args.stable_epochs} "
            f"accuracy={final_metrics['accuracy']:.2f}% "
            f"loss={final_metrics['loss']:.5f}"
        )

    train_seconds = time.time() - start_train
    student.eval()

    # Save exactly where the regular ADDFL engine expects the cached Adv model.
    output_dir = Path(args.output_dir)
    cache_dir = Path(args.model_cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    adv_checkpoint = cache_dir / "model_adv.pth"
    torch.save(student.state_dict(), adv_checkpoint)
    torch.save(student.state_dict(), output_dir / "model_adv_stable.pth")

    stable_summary = {
        "dataset": args.dataset_name,
        "noise_type": args.noise_type,
        "model": args.model_name,
        "seed": args.seed,
        "epochs": args.stable_epochs,
        "feature_lr": args.feature_lr,
        "classifier_lr": args.classifier_lr,
        "weight_decay": args.weight_decay,
        "epsilon": args.epsilon,
        "alpha": args.alpha,
        "attack_steps": args.stable_attack_steps,
        "kd_weight": args.kd_weight,
        "temperature": args.temperature,
        "optimizer": "SGD(momentum=0.9,nesterov=True)",
        "bn_affine_frozen": True,
        "bn_running_statistics_frozen": True,
        "train_samples": len(train_ds),
        "test_samples": len(test_ds),
        "clean_test": clean_metrics,
        "adv_test": final_metrics,
        "stable_training_seconds": train_seconds,
        "checkpoint": str(adv_checkpoint),
    }
    with (output_dir / "stable_training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(stable_summary, f, indent=2, ensure_ascii=False)

    print(f"[SAVED] stable Adv checkpoint: {adv_checkpoint}")
    print(
        f"[STABLE TRAIN DONE] clean_acc={clean_metrics['accuracy']:.2f}% | "
        f"adv_acc={final_metrics['accuracy']:.2f}% | "
        f"time={train_seconds/60:.2f} min"
    )

    # Reuse the just-created stable Adv checkpoint and execute the complete
    # ADDFL feature extraction + synthetic proxy + Logistic Regression ranking.
    args.reuse_model_cache = True
    print("\n" + "=" * 88)
    print("[ADDFL] Start feature extraction and fault ranking with stable Adv model")
    print("=" * 88)
    pipeline_start = time.time()
    sorted_pairs = engine.run()
    pipeline_seconds = time.time() - pipeline_start

    detection_metrics = calculate_detection_metrics(
        sorted_pairs, args.train_noisy_root
    )
    if detection_metrics is not None:
        detection_metrics["pipeline_seconds"] = pipeline_seconds
        with (output_dir / "detection_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(detection_metrics, f, indent=2, ensure_ascii=False)

    print("\n" + "#" * 88)
    print(f"[FINAL RESULT] Row experiment: {args.dataset_name} | "
          f"{args.noise_type} | {args.model_name}")
    print(f"  Clean test accuracy : {clean_metrics['accuracy']:.2f}%")
    print(f"  Stable Adv accuracy : {final_metrics['accuracy']:.2f}%")
    print(f"  Train samples       : {len(train_ds)}")
    print(f"  Stable train time   : {train_seconds/60:.2f} min")
    print(f"  ADDFL pipeline time : {pipeline_seconds/60:.2f} min")
    if detection_metrics is not None:
        print(f"  Fault ratio         : {detection_metrics['fault_ratio']*100:.2f}% "
              f"({detection_metrics['num_faulty']}/{detection_metrics['num_samples']})")
        print(f"  APFD                : {detection_metrics['APFD']:.6f}")
        print(f"  POBL@10%            : {detection_metrics['POBL@10%']:.6f}")
        print(f"  POBL@20%            : {detection_metrics['POBL@20%']:.6f}")
        print(f"  POBL@30%            : {detection_metrics['POBL@30%']:.6f}")
        print(f"  RAUC                : {detection_metrics['RAUC']:.6f}")
        print(f"  ROC-AUC             : {detection_metrics['ROC_AUC']:.6f}")
    else:
        print("  Detection metrics   : unavailable (see name2isfault.json warning)")
    print_top_ranked(sorted_pairs, top_k=10)
    print(f"  Output directory    : {output_dir}")
    print("#" * 88 + "\n")


if __name__ == "__main__":
    main()
