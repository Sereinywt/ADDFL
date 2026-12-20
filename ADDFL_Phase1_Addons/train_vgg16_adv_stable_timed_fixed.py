#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stable adversarial fine-tuning for CIFAR-10 VGG-16 in ADDFL.

Design:
- Start from the original clean VGG-16 checkpoint.
- Keep all convolutional and classifier weights trainable.
- Freeze BatchNorm running statistics and affine parameters.
- Use a small layer-specific learning rate.
- Weight observed-label losses by the clean teacher's confidence in the observed label.
- Add confidence-weighted KL distillation to preserve the clean model's predictions.
- Save the trained adversarial checkpoint to model_cache/model_adv.pth so that
  adversarial_phase1_rebuttal.py can reuse it with --reuse_model_cache.
"""

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from argparse import Namespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import adversarial_phase1_rebuttal as phase1


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def freeze_bn(module):
    """Keep BN in evaluation mode and freeze affine parameters."""
    for m in module.modules():
        if isinstance(m, _BatchNorm):
            m.eval()
            if m.weight is not None:
                m.weight.requires_grad_(False)
            if m.bias is not None:
                m.bias.requires_grad_(False)


def weighted_mean(values, weights):
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    histogram = None

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, dtype=torch.long, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1)

        correct += (pred == labels).sum().item()
        total += labels.numel()
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()

        if histogram is None:
            histogram = torch.zeros(
                probs.shape[1], dtype=torch.long, device="cpu"
            )
        histogram += torch.bincount(
            pred.detach().cpu(), minlength=probs.shape[1]
        )

    return {
        "accuracy": 100.0 * correct / max(total, 1),
        "loss": loss_sum / max(total, 1),
        "prediction_histogram": histogram.tolist() if histogram is not None else [],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", choices=["CIFAR10", "CIFAR100"], default="CIFAR10")
    parser.add_argument("--class_path", required=True)
    parser.add_argument("--model_args", required=True)
    parser.add_argument("--model_clean_path", required=True)
    parser.add_argument("--train_noisy_root", required=True)
    parser.add_argument("--test_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_cache_dir", required=True)
    parser.add_argument("--image_size", default="(32,32,3)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--feature_lr", type=float, default=5e-6)
    parser.add_argument("--classifier_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--alpha", type=float, default=0.002)
    parser.add_argument("--attack_steps", type=int, default=3)
    parser.add_argument("--kd_weight", type=float, default=2.0)
    parser.add_argument("--temperature", type=float, default=2.0)
    args = parser.parse_args()

    seed_everything(args.seed)
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    device = torch.device(args.device)

    # Build the ADDFL engine only to reuse its exact model, preprocessing,
    # dataset, checkpoint-loading, and PGD implementations.
    engine_args = Namespace(
        device=args.device,
        class_path=args.class_path,
        model_args=args.model_args,
        image_size=args.image_size,
        output_dir=args.output_dir,
        model_cache_dir=args.model_cache_dir,
        model_name="VGG",
        dataset_name=args.dataset_name,
        model_clean_path=args.model_clean_path,
        allow_partial_checkpoint=False,
    )
    engine = phase1.AdversarialPhase1(engine_args)

    output_dir = Path(args.output_dir)
    cache_dir = Path(args.model_cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Original clean model / frozen teacher.
    teacher = engine._load_clean_model().to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Adversarial student starts from exactly the same clean checkpoint.
    student = copy.deepcopy(teacher).to(device)

    # All non-BN parameters remain trainable; BN affine and running statistics
    # are fixed to avoid the instability observed in the previous VGG runs.
    for p in student.parameters():
        p.requires_grad_(True)
    freeze_bn(student)

    feature_params = [
        p for name, p in student.named_parameters()
        if name.startswith("features.") and p.requires_grad
    ]
    classifier_params = [
        p for name, p in student.named_parameters()
        if name.startswith("classifier.") and p.requires_grad
    ]

    if not feature_params or not classifier_params:
        raise RuntimeError(
            "Expected VGG parameters under features.* and classifier.*; "
            "please check utils/models.py."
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
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        generator=generator,
        persistent_workers=(args.num_workers > 0),
    )

    # Clean test set is used only for reporting, never for checkpoint selection.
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

    clean_eval_t0 = time.perf_counter()
    clean_metrics = evaluate(teacher, test_loader, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    clean_eval_s = time.perf_counter() - clean_eval_t0
    print("=" * 78)
    print("CIFAR-10 VGG-16 | STABLE ADVERSARIAL FINE-TUNING")
    print("=" * 78)
    print(f"Clean teacher accuracy: {clean_metrics['accuracy']:.2f}%")
    print(f"Training samples: {len(train_ds)}")
    print(f"Trainable feature parameters: {sum(p.numel() for p in feature_params):,}")
    print(f"Trainable classifier parameters: {sum(p.numel() for p in classifier_params):,}")
    print("BN affine parameters: frozen")
    print("BN running statistics: frozen")
    print(
        f"epochs={args.epochs}, feature_lr={args.feature_lr:g}, "
        f"classifier_lr={args.classifier_lr:g}, epsilon={args.epsilon:g}, "
        f"alpha={args.alpha:g}, PGD steps={args.attack_steps}, "
        f"KD weight={args.kd_weight:g}"
    )

    T = args.temperature
    train_loop_t0 = time.perf_counter()
    optimizer_update_s = 0.0
    adv_eval_s = 0.0
    # Measure PGD generation locally. The imported legacy
    # adversarial_phase1_rebuttal module does not expose engine.stage_times.
    pgd_generation_s = 0.0

    for epoch in range(args.epochs):
        student.train()
        freeze_bn(student)

        total_loss = 0.0
        total_clean_ce = 0.0
        total_adv_ce = 0.0
        total_kd = 0.0
        total_seen = 0

        for step, (images, labels, _) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, dtype=torch.long, non_blocking=True)

            # Teacher confidence in each observed label. Incorrect labels and
            # unrelated replacement images generally receive smaller weights.
            with torch.no_grad():
                teacher_logits = teacher(images)
                teacher_probs = torch.softmax(teacher_logits, dim=1)
                observed_conf = teacher_probs.gather(
                    1, labels.view(-1, 1)
                ).squeeze(1)
                weights = observed_conf.square()
                weights = weights / weights.mean().clamp_min(1e-8)
                weights = weights.clamp(min=0.05, max=2.0)

            # Clean-view student output.
            freeze_bn(student)
            logits_clean = student(images)

            # PGD attack in raw [0,1] pixel units; engine handles normalization.
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            pgd_t0 = time.perf_counter()
            adv_images = engine.pgd_attack(
                student,
                images,
                labels,
                epsilon=args.epsilon,
                alpha=args.alpha,
                iters=args.attack_steps,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            pgd_generation_s += time.perf_counter() - pgd_t0
            # pgd_attack restores model.train(); put BN layers back in eval mode.
            freeze_bn(student)

            update_t0 = time.perf_counter()
            logits_adv = student(adv_images)

            ce_clean_each = F.cross_entropy(
                logits_clean, labels, reduction="none"
            )
            ce_adv_each = F.cross_entropy(
                logits_adv, labels, reduction="none"
            )
            ce_clean = weighted_mean(ce_clean_each, weights)
            ce_adv = weighted_mean(ce_adv_each, weights)

            # Confidence-weighted teacher-student consistency on the original
            # input view. This anchors the student to the clean model.
            kd_each = F.kl_div(
                F.log_softmax(logits_clean / T, dim=1),
                F.softmax(teacher_logits / T, dim=1),
                reduction="none",
            ).sum(dim=1) * (T * T)
            kd = weighted_mean(kd_each, weights)

            loss = 0.25 * ce_clean + 0.75 * ce_adv + args.kd_weight * kd

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in student.parameters() if p.requires_grad],
                max_norm=1.0,
            )
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            optimizer_update_s += time.perf_counter() - update_t0

            bs = labels.size(0)
            total_seen += bs
            total_loss += float(loss.detach()) * bs
            total_clean_ce += float(ce_clean.detach()) * bs
            total_adv_ce += float(ce_adv.detach()) * bs
            total_kd += float(kd.detach()) * bs

            if step % 100 == 0:
                print(
                    f"[Epoch {epoch+1}/{args.epochs}] "
                    f"step={step}/{len(train_loader)} "
                    f"loss={float(loss.detach()):.5f} "
                    f"cleanCE={float(ce_clean.detach()):.5f} "
                    f"advCE={float(ce_adv.detach()):.5f} "
                    f"KD={float(kd.detach()):.5f}"
                )

        print(
            f"[Epoch {epoch+1}/{args.epochs}] "
            f"mean_loss={total_loss/max(total_seen,1):.6f} "
            f"cleanCE={total_clean_ce/max(total_seen,1):.6f} "
            f"advCE={total_adv_ce/max(total_seen,1):.6f} "
            f"KD={total_kd/max(total_seen,1):.6f}"
        )

        # Report only; do not select a checkpoint using the test set.
        adv_eval_t0 = time.perf_counter()
        metrics = evaluate(student, test_loader, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        adv_eval_s = time.perf_counter() - adv_eval_t0
        print(
            f"[TEST report] epoch={epoch+1} "
            f"accuracy={metrics['accuracy']:.2f}% "
            f"loss={metrics['loss']:.5f} "
            f"prediction_histogram={metrics['prediction_histogram']}"
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_loop_s = time.perf_counter() - train_loop_t0
    # The training-loop wall time also contains PGD generation and per-epoch
    # test reporting. Subtract both to obtain the fine-tuning-only interval.
    training_excluding_pgd_s = max(
        0.0, training_loop_s - pgd_generation_s - adv_eval_s
    )

    student.eval()

    # Save where the normal ADDFL runner expects the cached Adv model.
    adv_checkpoint = cache_dir / "model_adv.pth"
    torch.save(student.state_dict(), adv_checkpoint)
    torch.save(student.state_dict(), output_dir / "model_adv_stable.pth")

    training_and_evaluation_wall_s = clean_eval_s + training_loop_s
    summary = {
        "training_method": "confidence_weighted_pgd_with_teacher_kl",
        "dataset": args.dataset_name,
        "model": "VGG",
        "seed": args.seed,
        "epochs": args.epochs,
        "feature_lr": args.feature_lr,
        "classifier_lr": args.classifier_lr,
        "weight_decay": args.weight_decay,
        "epsilon": args.epsilon,
        "alpha": args.alpha,
        "attack_steps": args.attack_steps,
        "kd_weight": args.kd_weight,
        "temperature": args.temperature,
        "bn_affine_frozen": True,
        "bn_running_statistics_frozen": True,
        "clean_test": clean_metrics,
        "adv_test": metrics,
        "timing": {
            "clean_test_evaluation_s": float(clean_eval_s),
            "pgd_adversarial_example_generation_s": float(pgd_generation_s),
            "adversarial_finetuning_excluding_pgd_s": float(training_excluding_pgd_s),
            "adversarial_optimizer_update_s": float(optimizer_update_s),
            "adversarial_training_loop_total_s": float(training_loop_s),
            "adv_test_evaluation_s": float(adv_eval_s),
            "training_and_evaluation_wall_s": float(training_and_evaluation_wall_s),
            "note": "Optimizer-update time is nested within adversarial_finetuning_excluding_pgd_s; do not add it twice. The training-loop total includes PGD and per-epoch test evaluation; total_training_script_s is clean evaluation plus training loop and excludes startup/final serialization.",
        },
        "checkpoint": str(adv_checkpoint),
    }
    with open(output_dir / "stable_training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("=" * 78)
    print(f"[SAVED] {adv_checkpoint}")
    print(
        f"[FINAL] Clean={clean_metrics['accuracy']:.2f}% | "
        f"Adv={metrics['accuracy']:.2f}%"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
